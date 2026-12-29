import { hostname, userInfo } from 'node:os';
import { describe, expect, it } from 'vitest';
import { fakeAnswer, fakeRun } from './recording.fixture';
import { loadRecordings, RECORDED } from './recordings';

const files = (over: Record<string, unknown> = {}) => ({
  '../data/recordings/batching-on.json': fakeRun('on'),
  '../data/recordings/batching-off.json': fakeRun('off'),
  '../data/recordings/answer.json': fakeAnswer(),
  ...over,
});

describe('loadRecordings', () => {
  it('finds the two runs and the answer', () => {
    const { runs, answer } = loadRecordings(files());
    expect([runs?.on.batching, runs?.off.batching, answer?.prompt]).toEqual(['on', 'off', 'Say it']);
  });

  it('gives no comparison when one run is missing or damaged', () => {
    expect(loadRecordings(files({ '../data/recordings/batching-off.json': { format: 1 } })).runs).toBeNull();
    expect(loadRecordings({})).toEqual({ runs: null, answer: null });
  });
});

// Reads the files that make record-demo wrote.
describe('the recordings in this repository', () => {
  const written = import.meta.glob('../data/recordings/*.json', { eager: true, import: 'default' });

  it('can all be read', () => {
    const { runs, answer } = RECORDED;
    expect([runs?.on, runs?.off, answer].filter(Boolean)).toHaveLength(Object.keys(written).length);
  });

  it.runIf(RECORDED.runs)('compare the same load on the same machine, with every question answered', () => {
    const { on, off } = RECORDED.runs!;
    expect([on.batching, off.batching]).toEqual(['on', 'off']);
    expect(off.load).toEqual(on.load);
    expect(off.machine).toEqual(on.machine);
    expect(off.model).toBe(on.model);
    for (const run of [on, off]) expect(run.requests).toHaveLength(run.load.users * run.load.requests_per_user);
  });

  // They are published. make record-demo runs this right after recording, so on the Mac whose names must not be in them.
  it('say nothing about the Mac except its model, its state and the versions', () => {
    const known = ['name', 'memory_gb', 'cpu', 'macos', 'power', 'load_average', 'mlx', 'mlx-lm', 'transformers'];
    for (const file of Object.values(written) as Array<{ machine: object }>) {
      expect(Object.keys(file.machine)).toEqual(known);
      const text = JSON.stringify(file);
      for (const secret of ['/Users/', '/home/', '.local', '@']) expect(text).not.toContain(secret);
      // Whole words, because "max" is also in max_tokens and "Mac" in MacBook.
      for (const name of [userInfo().username, hostname()]) expect(text.split(/[^\w.-]+/)).not.toContain(name);
    }
  });
});
