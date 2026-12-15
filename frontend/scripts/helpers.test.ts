import { describe, expect, it } from 'vitest';
import { finishRequest, hasLoad, isoWithOffset, parseRecordArgs, recordingName, requestLine, serverFromEnv, slug, totalsLine, trimFrames } from './helpers.ts';

describe('serverFromEnv', () => {
  it('defaults to the local server and sends the secret only when set', () => {
    expect(serverFromEnv({})).toEqual({ url: 'http://127.0.0.1:8000', headers: {} });
    expect(serverFromEnv({ SASTA_URL: 'http://h:9/', SHARED_SECRET: 's' })).toEqual({ url: 'http://h:9', headers: { 'X-Shared-Secret': 's' } });
  });
});

describe('parseRecordArgs', () => {
  it('reads label and seconds, defaulting to 40 seconds', () => {
    expect(parseRecordArgs(['--label', 'batching off, 8 users', '--seconds', '30'])).toEqual({ label: 'batching off, 8 users', seconds: 30 });
    expect(parseRecordArgs(['--label', 'x'])).toEqual({ label: 'x', seconds: 40 });
  });
  it('returns a message for a missing label or a bad duration', () => {
    expect(parseRecordArgs([])).toMatch(/--label/);
    expect(parseRecordArgs(['--label', 'x', '--seconds', 'abc'])).toMatch(/--seconds/);
  });
});

describe('file names', () => {
  it('slugs the label and stamps local time', () => {
    expect(slug('Batching off, 8 users!')).toBe('batching-off-8-users');
    expect(recordingName('Batching off', new Date(2026, 11, 5, 9, 4, 3))).toBe('batching-off-20261205-090403.json');
  });
  it('writes a numeric offset', () => {
    expect(isoWithOffset(new Date(2026, 0, 2, 3, 4, 5))).toMatch(/^2026-01-02T03:04:05[+-]\d\d:\d\d$/);
  });
});

describe('summary lines', () => {
  it('prints one request and counts 429s apart from errors in the totals', () => {
    expect(requestLine({ client: 2, status: 200, tokens: 128, firstTokenMs: 312.4 })).toBe('client 2  status 200  128 tokens  first token 312 ms');
    expect(requestLine({ client: 1, status: 429, tokens: 0, firstTokenMs: null })).toContain('first token -');
    const line = totalsLine(
      [
        { client: 1, status: 200, tokens: 100, firstTokenMs: 1 },
        { client: 2, status: 429, tokens: 0, firstTokenMs: null },
        { client: 3, status: 'error', tokens: 0, firstTokenMs: null },
      ],
      2
    );
    expect(line).toBe('1 ok, 1 rejected with 429, 1 errors, 100 tokens in 2.0 s, 50.0 tok/s');
  });
});

describe('finishRequest', () => {
  it('turns a mid-stream error into an error with no tokens', () => {
    expect(finishRequest(1, 200, { streamError: 'boom', usage: { completion_tokens: 9 } }, 50)).toEqual({ client: 1, status: 'error', tokens: 0, firstTokenMs: null });
  });
  it('keeps a 429 as its own status and reads tokens from usage on success', () => {
    expect(finishRequest(2, 429, {}, null).status).toBe(429);
    expect(finishRequest(3, 200, { usage: { completion_tokens: 128 } }, 80)).toEqual({ client: 3, status: 200, tokens: 128, firstTokenMs: 80 });
  });
});

const stats = (active: number, waiting = 0) => ({ active, waiting }) as never;

describe('trimFrames and hasLoad', () => {
  it('drops failed polls at both ends and restarts t at the first kept frame', () => {
    const frames = [
      { t: 0, stats: null },
      { t: 250, stats: stats(1) },
      { t: 500, stats: null },
      { t: 750, stats: stats(0, 2) },
      { t: 1000, stats: null },
    ];
    expect(trimFrames(frames).map((f) => f.t)).toEqual([0, 250, 500]);
    expect(trimFrames([{ t: 0, stats: null }])).toEqual([]);
  });
  it('sees an idle recording as having no load', () => {
    expect(hasLoad([{ t: 0, stats: stats(0) }])).toBe(false);
    expect(hasLoad([{ t: 0, stats: stats(0) }, { t: 1, stats: stats(0, 1) }])).toBe(true);
  });
});
