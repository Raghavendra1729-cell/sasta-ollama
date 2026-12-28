import { describe, expect, it } from 'vitest';
import { frameAt, laneStates, loadSentence, machineName, parseRecording, recordedDay, runNumbers } from './recording';
import { fakeRun } from './recording.fixture';

describe('parseRecording', () => {
  it('accepts a run, also with a failed poll in it', () => {
    const run = fakeRun('on');
    run.frames[3].stats = null;
    expect(parseRecording(run)).toBe(run);
  });

  it.each([
    ['nothing', null],
    ['another format', { ...fakeRun('on'), format: 1 }],
    ['no frames', { ...fakeRun('on'), frames: [] }],
    ['a first poll that failed', { ...fakeRun('on'), frames: [{ t: 0, stats: null }, ...fakeRun('on').frames] }],
    ['no requests', { ...fakeRun('on'), requests: [] }],
    ['a request that ends before it was sent', { ...fakeRun('on'), requests: [{ user: 0, sent: 10, first_token: 5, done: 4, tokens: 1 }] }],
    ['frames that go back in time', { ...fakeRun('on'), frames: [...fakeRun('on').frames].reverse() }],
    ['stats without rows', { ...fakeRun('on'), frames: [{ t: 0, stats: { waiting: 0, max_batch: 1, max_queue: 1, batching: 'on' } }] }],
    ['no machine', { ...fakeRun('on'), machine: 'mine' }],
    ['no load', { ...fakeRun('on'), load: { users: 3 } }],
  ])('refuses %s', (_name, raw) => {
    expect(parseRecording(raw)).toBeNull();
  });
});

describe('runNumbers', () => {
  it('counts from the first question sent to the last answer finished', () => {
    expect(runNumbers(fakeRun('on'))).toEqual({ servedMs: 4000, tokensPerSecond: 75, firstTokenMs: 300 });
    expect(runNumbers(fakeRun('off'))).toEqual({ servedMs: 12000, tokensPerSecond: 25, firstTokenMs: 4200 });
  });

  it('measures the wait for the first token from when that request was sent', () => {
    const run = fakeRun('on');
    run.requests = run.requests.map((r) => ({ ...r, sent: 100 }));
    expect(runNumbers(run)).toMatchObject({ servedMs: 3900, firstTokenMs: 200 });
  });
});

describe('laneStates', () => {
  it('keeps every request of the run, however long ago it ended', () => {
    const run = fakeRun('off');
    const last = laneStates(run)[run.frames.length - 1];
    expect(last.tracks.map((t) => [t.id, t.firstSeen, t.live])).toEqual([
      ['req_0', 0, false],
      ['req_1', 4000, false],
      ['req_2', 8000, false],
    ]);
    expect(last.lanes).toBe(1);
  });

  it('holds the lanes when a poll failed', () => {
    const run = fakeRun('on');
    run.frames[4].stats = null;
    const states = laneStates(run);
    expect(states[4]).toBe(states[3]);
    expect(states[5].tracks).toHaveLength(3);
  });
});

describe('frameAt', () => {
  it('gives the last frame that is not in the future', () => {
    const { frames } = fakeRun('on');
    expect([0, 249, 250, 999_999].map((t) => frameAt(frames, t))).toEqual([0, 0, 1, frames.length - 1]);
  });
});

describe('labels', () => {
  it('writes the day as it was where the run was recorded', () => {
    expect(recordedDay({ recorded_at: '2026-12-29T23:30:00-08:00' })).toBe('29 December 2026');
  });

  it('names the machine', () => {
    expect(machineName(fakeRun('on').machine)).toBe('MacBook Air with an Apple M2 and 16 GB');
  });

  it('describes the load', () => {
    expect(loadSentence({ users: 8, requests_per_user: 3, max_tokens: 128 })).toBe('8 users ask 3 questions each, with at most 128 tokens per answer.');
    expect(loadSentence(fakeRun('on').load)).toContain('1 question each');
  });
});
