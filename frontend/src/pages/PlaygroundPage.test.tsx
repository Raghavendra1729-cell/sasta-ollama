// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { PlaygroundPage } from './PlaygroundPage';

const enc = new TextEncoder();

function sse(): Response {
  const frame = (text: string, p: number) =>
    `data: ${JSON.stringify({
      choices: [{ delta: { content: text }, finish_reason: null }],
      sasta: { itl_ms: 5, batch_size: 1, top5: [{ token: text, p }, { token: 'x', p: 0.1 }] },
    })}\n\n`;
  const body = frame('Hello', 0.9) + frame(' world', 0.3) + 'data: [DONE]\n\n';
  const stream = new ReadableStream({
    start(c) {
      c.enqueue(enc.encode(body));
      c.close();
    },
  });
  return new Response(stream, { status: 200 });
}

const failing = (status: number, headers: Record<string, string> = {}) =>
  new Response(JSON.stringify({ error: { message: 'nope' } }), { status, headers });

function send(fetchMock: ReturnType<typeof vi.fn>) {
  vi.stubGlobal('fetch', fetchMock);
  render(<PlaygroundPage status="ready" />);
  fireEvent.change(screen.getByLabelText('Prompt'), { target: { value: 'hi' } });
  fireEvent.click(screen.getByRole('button', { name: 'Generate' }));
}

const sentBody = (fetchMock: ReturnType<typeof vi.fn>) => JSON.parse(fetchMock.mock.calls[0][1].body);

beforeEach(() => {
  vi.useRealTimers();
  Element.prototype.scrollIntoView = vi.fn();
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe('PlaygroundPage', () => {
  it('shows the empty state before the first run', () => {
    render(<PlaygroundPage status="ready" />);
    expect(screen.getByText(/Ask something to see each word/)).toBeTruthy();
    const question = 'Explain in two sentences why a hash map lookup is fast.';
    fireEvent.click(screen.getByRole('button', { name: question }));
    expect((screen.getByLabelText('Prompt') as HTMLTextAreaElement).value).toBe(question);
  });

  it('renders one button per token, selects on click, and sends debug', async () => {
    const fetchMock = vi.fn(async () => sse());
    send(fetchMock);
    await screen.findByText('Hello', { selector: '.tok' });
    expect(document.querySelectorAll('.tok')).toHaveLength(2);
    const world = document.getElementById('token-1') as HTMLElement;
    expect(world.className).toContain('is-low');
    fireEvent.click(world);
    expect(world.getAttribute('aria-pressed')).toBe('true');
    expect(document.getElementById('step-1')?.getAttribute('aria-pressed')).toBe('true');
    expect(sentBody(fetchMock).debug).toBe(true);
  });

  it('has Stop as the last button, so a double click on it does not hit Clear', () => {
    send(vi.fn(() => new Promise(() => {})));
    const names = screen.getAllByRole('button').map((b) => b.textContent);
    expect(names.indexOf('Stop')).toBe(names.indexOf('Clear') + 1);
  });

  it('sends no debug when alternatives are off and says so', async () => {
    const fetchMock = vi.fn(async () => sse());
    vi.stubGlobal('fetch', fetchMock);
    render(<PlaygroundPage status="ready" />);
    fireEvent.click(screen.getByLabelText('Show alternatives'));
    fireEvent.change(screen.getByLabelText('Prompt'), { target: { value: 'hi' } });
    fireEvent.click(screen.getByRole('button', { name: 'Generate' }));
    await screen.findByText('Alternatives are off for this answer.');
    expect('debug' in sentBody(fetchMock)).toBe(false);
  });

  it('shows server unreachable when fetch rejects', async () => {
    send(vi.fn(async () => Promise.reject(new TypeError('failed'))));
    expect(await screen.findByText(/Server unreachable/)).toBeTruthy();
  });

  it('keeps the text and tells the truth when the connection breaks in the middle of an answer', async () => {
    const half = `data: ${JSON.stringify({ choices: [{ delta: { content: 'Half' }, finish_reason: null }] })}\n\n`;
    const body = new ReadableStream({ start: (c) => c.enqueue(enc.encode(half)), pull: (c) => c.error(new TypeError('network error')) });
    send(vi.fn(async () => new Response(body)));
    await screen.findByText('The connection to the server failed.');
    screen.getByText('Half', { selector: '.prose' });
  });

  it('shows the loading title on 503', async () => {
    send(vi.fn(async () => failing(503)));
    expect(await screen.findByText(/Model is loading/)).toBeTruthy();
  });

  it('shows not authorised on 401', async () => {
    send(vi.fn(async () => failing(401)));
    expect(await screen.findByText(/Not authorised/)).toBeTruthy();
  });

  it('counts down the Generate button after a 429', async () => {
    vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval'] });
    send(vi.fn(async () => failing(429, { 'Retry-After': '2' })));
    const button = (await screen.findByRole('button', { name: 'Retry in 2' })) as HTMLButtonElement;
    expect(button.disabled).toBe(true);
    expect(screen.getByText('The queue is full.')).toBeTruthy();
    act(() => {
      vi.advanceTimersByTime(1000);
    });
    expect(screen.getByRole('button', { name: 'Retry in 1' })).toBeTruthy();
    act(() => {
      vi.advanceTimersByTime(1000);
    });
    expect((screen.getByRole('button', { name: 'Generate' }) as HTMLButtonElement).disabled).toBe(false);
  });

  it('offers the examples again after a request that got no answer', async () => {
    send(vi.fn(async () => failing(429, { 'Retry-After': '2' })));
    await screen.findByText('The queue is full.');
    screen.getByText(/Ask something to see each word/);
    expect(screen.queryByText('Error')).toBeNull();
  });

  it('says that the model is not ready, whatever the reason', () => {
    render(<PlaygroundPage status="unreachable" />);
    screen.getByText('The model is not ready.');
  });

  it('says so when the server sends no alternatives', async () => {
    const plain = () => {
      const body = `data: ${JSON.stringify({ choices: [{ delta: { content: 'Hi' }, finish_reason: null }] })}\n\ndata: [DONE]\n\n`;
      return new Response(new ReadableStream({ start: (c) => (c.enqueue(enc.encode(body)), c.close()) }));
    };
    send(vi.fn(async () => plain()));
    expect(await screen.findByText('The server sent no alternatives for this answer.')).toBeTruthy();
  });

  it('moves between tokens with the arrow keys and keeps one tab stop', async () => {
    send(vi.fn(async () => sse()));
    await screen.findByText('Hello', { selector: '.tok' });
    const [first, second] = Array.from(document.querySelectorAll<HTMLButtonElement>('.tok'));
    expect(first.tabIndex).toBe(0);
    expect(second.tabIndex).toBe(-1);
    first.focus();
    fireEvent.keyDown(first, { key: 'ArrowRight' });
    expect(document.activeElement).toBe(second);
    expect(second.tabIndex).toBe(0);
    expect(second.textContent).toBe('world');
  });
});
