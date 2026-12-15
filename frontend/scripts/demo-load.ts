import { createSseParser } from '../src/api/sse.ts';
import { LOAD_PROMPTS } from '../src/lib/presets.ts';
import { finishRequest, requestLine, serverFromEnv, totalsLine, type RequestResult } from './helpers.ts';

const CLIENTS = 8;
const PER_CLIENT = 3;
const TIMEOUT_MS = 60_000;
const { url, headers } = serverFromEnv(process.env);
let unreachable = false;

async function request(client: number, prompt: string): Promise<RequestResult> {
  const began = performance.now();
  let firstTokenMs: number | null = null;
  const parser = createSseParser({
    onContent: () => {
      firstTokenMs ??= performance.now() - began;
    },
  });
  const res = await fetch(`${url}/v1/chat/completions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...headers },
    signal: AbortSignal.timeout(TIMEOUT_MS),
    body: JSON.stringify({
      messages: [{ role: 'user', content: prompt }],
      max_tokens: 128,
      temperature: 0,
      stream: true,
      stream_options: { include_usage: true },
    }),
  });
  if (!res.ok || !res.body) {
    await res.body?.cancel();
    return finishRequest(client, res.status, {}, null);
  }
  const decoder = new TextDecoder();
  for await (const chunk of res.body) {
    if (parser.feed(decoder.decode(chunk, { stream: true }))) break;
  }
  parser.finish();
  return finishRequest(client, res.status, parser.end, firstTokenMs);
}

async function runClient(client: number): Promise<RequestResult[]> {
  const results: RequestResult[] = [];
  for (let i = 0; i < PER_CLIENT && !unreachable; i += 1) {
    const prompt = LOAD_PROMPTS[(client + i * CLIENTS) % LOAD_PROMPTS.length];
    try {
      results.push(await request(client, prompt));
    } catch {
      if (results.length === 0) unreachable = true;
      results.push({ client, status: 'error', tokens: 0, firstTokenMs: null });
    }
    if (!unreachable) console.log(requestLine(results[results.length - 1]));
  }
  return results;
}

const began = performance.now();
const all = (await Promise.all(Array.from({ length: CLIENTS }, (_, i) => runClient(i + 1)))).flat();
if (unreachable) console.error(`Could not reach ${url}. Start the server first, or set SASTA_URL.`);
console.log(totalsLine(all, (performance.now() - began) / 1000));
process.exitCode = all.some((r) => r.status === 200) ? 0 : 1;
