import type { FinishReason, RequestStats, StepInfo, StreamChunk, Usage } from './types';

export interface StreamHandlers {
  onContent?: (text: string, info: Partial<StepInfo> | undefined) => void;
  onFinish?: (reason: FinishReason | null, stats: RequestStats | undefined) => void;
  onUsage?: (usage: Usage) => void;
}

export interface StreamEnd {
  reason: FinishReason | null;
  stats?: RequestStats;
  usage?: Usage;
  streamError?: string;
}

export interface SseParser {
  end: StreamEnd;
  // Returns true once the stream is over ([DONE] or an error frame).
  feed: (text: string) => boolean;
  // Reads what is left; a stream that never ended is recorded as a streamError.
  finish: () => void;
}

export function createSseParser(handlers: StreamHandlers): SseParser {
  const end: StreamEnd = { reason: null };
  let buffer = '';
  let over = false;

  const handleLine = (raw: string): boolean => {
    const line = raw.trim();
    if (!line.startsWith('data:')) return false;
    const payload = line.slice(5).trim();
    if (payload === '[DONE]') return (over = true);
    let chunk: StreamChunk;
    try {
      chunk = JSON.parse(payload);
    } catch {
      return false;
    }
    if (chunk.error) {
      end.streamError = chunk.error.message;
      return (over = true);
    }
    const choice = chunk.choices?.[0];
    const text = choice?.delta?.content;
    if (text) handlers.onContent?.(text, chunk.sasta);
    if (choice?.finish_reason) {
      end.reason = choice.finish_reason;
      end.stats = chunk.sasta?.stats;
      handlers.onFinish?.(end.reason, end.stats);
    }
    if (chunk.usage) {
      end.usage = chunk.usage;
      handlers.onUsage?.(chunk.usage);
    }
    return false;
  };

  return {
    end,
    feed(text) {
      buffer += text;
      const lines = buffer.split(/\r?\n/);
      buffer = lines.pop() ?? '';
      return lines.some(handleLine);
    },
    finish() {
      buffer.split(/\r?\n/).forEach(handleLine);
      buffer = '';
      if (!over) end.streamError = 'The stream ended before the answer was complete.';
    },
  };
}
