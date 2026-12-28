import { percentile } from './format';
import { advance, emptyTimeline, type LaneStats, type TimelineState } from './timeline';

// Times are milliseconds since the first question of the run was sent.
export interface RecordedRequest {
  user: number;
  sent: number;
  first_token: number;
  done: number;
  tokens: number;
}

export interface Machine {
  name: string;
  cpu: string;
  memory_gb: number;
}

export interface Recording {
  format: 2;
  batching: 'on' | 'off';
  recorded_at: string;
  machine: Machine;
  model: string;
  load: { users: number; requests_per_user: number; max_tokens: number };
  interval_ms: number;
  requests: RecordedRequest[];
  frames: Array<{ t: number; stats: LaneStats | null }>;
}

export interface RunNumbers {
  servedMs: number;
  tokensPerSecond: number;
  firstTokenMs: number;
}

export const isObj = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v);
export const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
export const hasNumbers = (v: Record<string, unknown>, keys: string[]) => keys.every((k) => isNum(v[k]));

export function isMachine(v: unknown): v is Machine {
  return isObj(v) && typeof v.name === 'string' && typeof v.cpu === 'string' && isNum(v.memory_gb);
}

function isLaneStats(v: unknown): boolean {
  return (
    isObj(v) &&
    hasNumbers(v, ['waiting', 'max_batch', 'max_queue']) &&
    (v.batching === 'on' || v.batching === 'off') &&
    Array.isArray(v.rows) &&
    v.rows.every((r) => isObj(r) && typeof r.id === 'string' && isNum(r.generated)) &&
    isObj(v.totals) &&
    isNum(v.totals.rejected_429)
  );
}

function isRequest(v: unknown): boolean {
  if (!isObj(v) || !hasNumbers(v, ['user', 'sent', 'first_token', 'done', 'tokens'])) return false;
  const { sent, first_token, done } = v as unknown as RecordedRequest;
  return sent <= first_token && first_token <= done;
}

function areFrames(v: unknown): boolean {
  if (!Array.isArray(v) || !isObj(v[0]) || v[0].stats === null) return false;
  return v.every((f, i) => isObj(f) && isNum(f.t) && (i === 0 || f.t >= v[i - 1].t) && (f.stats === null || isLaneStats(f.stats)));
}

export function parseRecording(raw: unknown): Recording | null {
  const ok =
    isObj(raw) &&
    raw.format === 2 &&
    (raw.batching === 'on' || raw.batching === 'off') &&
    typeof raw.recorded_at === 'string' &&
    typeof raw.model === 'string' &&
    isMachine(raw.machine) &&
    isObj(raw.load) &&
    hasNumbers(raw.load, ['users', 'requests_per_user', 'max_tokens']) &&
    isNum(raw.interval_ms) &&
    Array.isArray(raw.requests) &&
    raw.requests.length > 0 &&
    raw.requests.every(isRequest) &&
    areFrames(raw.frames);
  return ok ? (raw as unknown as Recording) : null;
}

// The same definitions as in scripts/loadtest.py.
export function runNumbers({ requests }: Recording): RunNumbers {
  const servedMs = Math.max(...requests.map((r) => r.done)) - Math.min(...requests.map((r) => r.sent));
  const tokens = requests.reduce((sum, r) => sum + r.tokens, 0);
  return {
    servedMs,
    tokensPerSecond: tokens / (servedMs / 1000),
    firstTokenMs: percentile(requests.map((r) => r.first_token - r.sent), 50) ?? 0,
  };
}

// The lanes at every frame, so the player can jump to any moment. A failed poll keeps the lanes before it.
export function laneStates(rec: Recording): TimelineState[] {
  let state = emptyTimeline();
  return rec.frames.map(({ t, stats }) => {
    if (stats) state = advance(state, { t, stats }, Infinity);
    return state;
  });
}

export function frameAt(frames: Recording['frames'], at: number): number {
  const next = frames.findIndex((f) => f.t > at);
  return next < 0 ? frames.length - 1 : Math.max(0, next - 1);
}

// The day as written in the file, not converted to the time zone of the viewer.
export function recordedDay({ recorded_at }: { recorded_at: string }): string {
  const day = new Date(`${recorded_at.slice(0, 10)}T00:00:00Z`);
  return day.toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' });
}

export const machineName = (m: Machine) => `${m.name} with an ${m.cpu} and ${m.memory_gb} GB`;

export const loadSentence = ({ users, requests_per_user: each, max_tokens }: Recording['load']) =>
  `${users} users ask ${each} ${each === 1 ? 'question' : 'questions'} each, with at most ${max_tokens} tokens per answer.`;
