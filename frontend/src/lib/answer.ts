import type { FinishReason, RequestStats, Top5Entry } from '../api/types';
import type { Step } from '../hooks/useChatStream';
import { hasNumbers, isMachine, isNum, isObj, type Machine } from './recording';

interface RecordedStep {
  text: string;
  itl_ms: number;
  batch_size: number;
  top5: Top5Entry[];
}

export interface RecordedAnswer {
  format: 1;
  recorded_at: string;
  machine: Machine;
  model: string;
  prompt: string;
  steps: RecordedStep[];
  stats: RequestStats;
  finish: FinishReason;
}

const isCandidate = (v: unknown) => isObj(v) && typeof v.token === 'string' && isNum(v.p);

function isStep(v: unknown): boolean {
  return (
    isObj(v) &&
    hasNumbers(v, ['itl_ms', 'batch_size']) &&
    typeof v.text === 'string' &&
    Array.isArray(v.top5) &&
    v.top5.length > 0 &&
    v.top5.every(isCandidate)
  );
}

export function parseAnswer(raw: unknown): RecordedAnswer | null {
  const ok =
    isObj(raw) &&
    raw.format === 1 &&
    typeof raw.recorded_at === 'string' &&
    typeof raw.model === 'string' &&
    typeof raw.prompt === 'string' &&
    isMachine(raw.machine) &&
    Array.isArray(raw.steps) &&
    raw.steps.length > 0 &&
    raw.steps.every(isStep) &&
    isObj(raw.stats) &&
    hasNumbers(raw.stats, ['ttft_ms', 'decode_tps', 'p95_itl_ms', 'decode_tokens', 'queue_wait_ms', 'peak_memory_gb']) &&
    (raw.finish === 'stop' || raw.finish === 'length');
  return ok ? (raw as unknown as RecordedAnswer) : null;
}

export function toSteps({ steps }: RecordedAnswer): Step[] {
  return steps.map((s, index) => ({ index, text: s.text, itlMs: s.itl_ms, batchSize: s.batch_size, top5: s.top5 }));
}

// The space before a digit is a token of its own and arrives together with the digit, so " 7" is the candidate "7".
export const chosenOf = (step: Step) =>
  step.top5.find((c) => c.token === step.text) ?? step.top5.find((c) => c.token === step.text.trimStart());

const chosenP = (step: Step) => chosenOf(step)?.p ?? 1;

// Where to start looking: the word whose own probability was lowest.
export function leastCertain(steps: Step[]): number {
  return steps.reduce((least, s) => (s.text.trim() && chosenP(s) < chosenP(steps[least]) ? s.index : least), 0);
}
