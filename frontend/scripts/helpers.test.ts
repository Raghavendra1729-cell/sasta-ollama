import { describe, expect, it } from 'vitest';
import { finishRequest, requestLine, serverFromEnv, totalsLine } from './helpers.ts';

describe('serverFromEnv', () => {
  it('defaults to the local server and sends the secret only when set', () => {
    expect(serverFromEnv({})).toEqual({ url: 'http://127.0.0.1:8000', headers: {} });
    expect(serverFromEnv({ SASTA_URL: 'http://h:9/', SHARED_SECRET: 's' })).toEqual({ url: 'http://h:9', headers: { 'X-Shared-Secret': 's' } });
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
