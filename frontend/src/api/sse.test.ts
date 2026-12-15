import { describe, expect, it } from 'vitest';
import { createSseParser } from './sse';

const frame = (obj: unknown) => `data: ${JSON.stringify(obj)}\n\n`;
const content = (text: string) => frame({ choices: [{ delta: { content: text }, finish_reason: null }] });

describe('createSseParser', () => {
  it('joins a frame split in the middle of a line', () => {
    const got: string[] = [];
    const parser = createSseParser({ onContent: (t) => got.push(t) });
    const whole = content('hello');
    expect(parser.feed(whole.slice(0, 20))).toBe(false);
    expect(got).toEqual([]);
    parser.feed(whole.slice(20));
    expect(got).toEqual(['hello']);
  });

  it('accepts CRLF line endings', () => {
    const got: string[] = [];
    const parser = createSseParser({ onContent: (t) => got.push(t) });
    parser.feed(content('a').replace(/\n/g, '\r\n') + content('b').replace(/\n/g, '\r\n'));
    expect(got).toEqual(['a', 'b']);
  });

  it('stops on an error frame and keeps its message', () => {
    const got: string[] = [];
    const parser = createSseParser({ onContent: (t) => got.push(t) });
    const over = parser.feed(content('x') + frame({ error: { message: 'boom', code: 'inference_failed' } }) + content('late'));
    expect(over).toBe(true);
    expect(parser.end.streamError).toBe('boom');
    expect(got).toEqual(['x']);
  });

  it('stops on [DONE] and records finish reason and usage', () => {
    const reasons: Array<string | null> = [];
    const parser = createSseParser({ onFinish: (r) => reasons.push(r) });
    parser.feed(frame({ choices: [{ delta: {}, finish_reason: 'stop' }] }));
    parser.feed(frame({ choices: [], usage: { prompt_tokens: 1, completion_tokens: 2, total_tokens: 3 } }));
    expect(parser.feed('data: [DONE]\n\n')).toBe(true);
    expect(reasons).toEqual(['stop']);
    expect(parser.end.reason).toBe('stop');
    expect(parser.end.usage?.total_tokens).toBe(3);
    expect(parser.end.streamError).toBeUndefined();
  });

  it('reads a last line that has no trailing newline when finish is called', () => {
    const got: string[] = [];
    const parser = createSseParser({ onContent: (t) => got.push(t) });
    parser.feed(content('tail').trimEnd());
    expect(got).toEqual([]);
    parser.finish();
    expect(got).toEqual(['tail']);
  });

  it('reports a stream that ends without [DONE] as failed', () => {
    const parser = createSseParser({});
    parser.feed(content('half an ans'));
    parser.finish();
    expect(parser.end.streamError).toBe('The stream ended before the answer was complete.');
  });

  it('does not report a finished stream as failed when finish is called after [DONE]', () => {
    const parser = createSseParser({});
    parser.feed(frame({ choices: [{ delta: {}, finish_reason: 'stop' }] }) + 'data: [DONE]\n\n');
    parser.finish();
    expect(parser.end.streamError).toBeUndefined();
  });
});
