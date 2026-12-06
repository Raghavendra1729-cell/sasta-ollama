import React, { useRef, useState } from 'react';
import '../tests.css';
import {
  clearPrefixCache,
  fetchMetrics,
  postRawChatPayload,
  runBurstRequest,
  sendChatCompletion,
  streamChatCompletion,
} from '../api';
import { CACHE_BENCHMARK_PROMPTS } from '../presets';
import {
  CompletionStats,
  FinishReason,
  MetricsResponse,
  TestStatus,
  TokenCandidate,
} from '../types';
import {
  formatInt,
  formatMs,
  formatOneDecimal,
  formatPercent,
  formatTps,
  formatTwoDecimal,
  visualizeToken,
} from '../utils';
import { InfoTip } from './InfoTip';

interface TestSuiteViewProps {
  connected: boolean;
  metrics: MetricsResponse | null;
  onRefreshTelemetry: () => Promise<void>;
}

interface Test1Result {
  coldTtftMs: number;
  warmTtftMs: number;
  followupTtftMs: number;
  coldHit: boolean;
  warmHit: boolean;
  followupHit: boolean;
  promptTokens: number;
  cachedPrefixTokens: number;
  speedup: number;
  minSpeedup: number;
  cacheMemoryMb: number;
  exactMatch: boolean;
  cloneSafe: boolean;
  coldText: string;
  warmText: string;
}

interface ItlSample {
  step: number;
  token: string;
  itlMs: number;
}

interface Test2Result {
  ttftMs: number;
  tpotMs: number;
  p50ItlMs: number;
  p95ItlMs: number;
  maxItlMs: number;
  sloMs: number;
  decodeTps: number;
  validProbSteps: number;
  totalProbSteps: number;
  samples: ItlSample[];
}

interface Test3Result {
  highTemp: number;
  topK: number;
  topP: number;
  exactMatch: boolean;
  greedySteps: number;
  greedyRank1Count: number;
  greedyRank1Rate: number;
  greedyStep0Top1Prob: number;
  greedyText: string;
  stochSteps: number;
  stochNonRank1Count: number;
  stochStep0Top1Prob: number;
  stochText: string;
  allTop5Valid: boolean;
  step0Flattened: boolean;
}

interface Test4Result {
  expectedCode: string;
  turn1TtftMs: number;
  turn2TtftMs: number;
  turn1Hit: boolean;
  turn2Hit: boolean;
  cachedPrefixTokens: number;
  promptTokens: number;
  codeRecalled: boolean;
  turn2Text: string;
}

interface Test5Result {
  hardCap: number;
  runAReason: FinishReason;
  runATokens: number;
  runAText: string;
  runAPassed: boolean;
  runBReason: FinishReason;
  runBTokens: number;
  runBText: string;
  runBPassed: boolean;
}

interface BurstChip {
  slot: number;
  status: number;
  retryAfter: string | null;
  latencyMs: number;
}

interface GuardProbe {
  label: string;
  status: number;
  latencyMs: number;
  detail: string;
}

interface Test6Result {
  burstTotal: number;
  okCount: number;
  shedCount: number;
  error5xxCount: number;
  otherErrCount: number;
  allShedHaveRetryAfter: boolean;
  chips: BurstChip[];
  abortedAtTokens: number;
  targetMaxTokens: number;
  cancelledBefore: number;
  cancelledAfter: number;
  cancelledDelta: number;
  elapsedMs: number;
  capturedText: string;
  guardProbes: GuardProbe[];
}

const INITIAL_STATUSES: Record<number, TestStatus> = {
  1: 'ready',
  2: 'ready',
  3: 'ready',
  4: 'ready',
  5: 'ready',
  6: 'ready',
};

function clampNum(value: number, min: number, max: number, fallback: number): number {
  if (!Number.isFinite(value)) return fallback;
  return Math.min(max, Math.max(min, value));
}

function parseIntOr(raw: string, fallback: number): number {
  const parsed = parseInt(raw, 10);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function parseFloatOr(raw: string, fallback: number): number {
  const parsed = parseFloat(raw);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function computePercentile(sorted: number[], quantile: number): number {
  if (sorted.length === 0) return 0;
  const idx = Math.min(sorted.length - 1, Math.round(quantile * (sorted.length - 1)));
  return sorted[idx];
}

function isValidTop5(candidates: TokenCandidate[], requireFive: boolean): boolean {
  if (requireFive ? candidates.length !== 5 : candidates.length === 0 || candidates.length > 5) {
    return false;
  }
  let sum = 0;
  for (let i = 0; i < candidates.length; i += 1) {
    const p = candidates[i].prob;
    if (!Number.isFinite(p) || p < 0 || p > 1) return false;
    if (i > 0 && p > candidates[i - 1].prob + 0.0005) return false;
    sum += p;
  }
  return sum <= 1.01;
}

function statusLabel(status: TestStatus): string {
  if (status === 'running') return 'Running…';
  if (status === 'pass') return 'Pass';
  if (status === 'fail') return 'Fail';
  return 'Ready';
}

function statusBadgeClass(status: TestStatus): string {
  if (status === 'pass') return 'badge-pass';
  if (status === 'fail') return 'badge-fail';
  if (status === 'running') return 'badge-running';
  return 'badge-neutral';
}

export const TestSuiteView: React.FC<TestSuiteViewProps> = ({
  connected,
  onRefreshTelemetry,
}) => {
  const [statuses, setStatuses] = useState<Record<number, TestStatus>>(INITIAL_STATUSES);
  const [runningAll, setRunningAll] = useState(false);
  const [errors, setErrors] = useState<Record<number, string | null>>({});

  // Test 1 — Prefix KV-Cache: Speedup & Exact Match
  const [t1PromptSize, setT1PromptSize] = useState<'450' | '900' | '1300'>('450');
  const [t1MaxTokens, setT1MaxTokens] = useState(32);
  const [t1MinSpeedup, setT1MinSpeedup] = useState(3);
  const [t1Result, setT1Result] = useState<Test1Result | null>(null);

  // Test 2 — Decode Latency & ITL Jitter
  const [t2Tokens, setT2Tokens] = useState(48);
  const [t2SloMs, setT2SloMs] = useState(65);
  const [t2Temp, setT2Temp] = useState(0.2);
  const [t2Result, setT2Result] = useState<Test2Result | null>(null);
  const [hoveredItl, setHoveredItl] = useState<ItlSample | null>(null);

  // Test 3 — Sampling Math: Greedy vs High Temp
  const [t3Tokens, setT3Tokens] = useState(24);
  const [t3HighTemp, setT3HighTemp] = useState(1.2);
  const [t3TopK, setT3TopK] = useState(40);
  const [t3TopP, setT3TopP] = useState(0.95);
  const [t3Result, setT3Result] = useState<Test3Result | null>(null);

  // Test 4 — Multi-Turn Context & Prefix Isolation
  const [t4CodeWord, setT4CodeWord] = useState('BLUE-42');
  const [t4PromptSize, setT4PromptSize] = useState<'450' | '900'>('450');
  const [t4MaxTokens, setT4MaxTokens] = useState(32);
  const [t4Result, setT4Result] = useState<Test4Result | null>(null);

  // Test 5 — Decode Loop Bounds (max_tokens & EOS)
  const [t5HardCap, setT5HardCap] = useState(12);
  const [t5Result, setT5Result] = useState<Test5Result | null>(null);

  // Test 6 — Resilience: 429 Load Shed, Cancel & 422 Guard
  const [t6Burst, setT6Burst] = useState(8);
  const [t6AbortAt, setT6AbortAt] = useState(8);
  const [t6Phase, setT6Phase] = useState('');
  const [t6Result, setT6Result] = useState<Test6Result | null>(null);

  const busyRef = useRef(false);
  const anyRunning = Object.values(statuses).some((s) => s === 'running') || runningAll;

  const passedCount = Object.values(statuses).filter((s) => s === 'pass').length;
  const failedCount = Object.values(statuses).filter((s) => s === 'fail').length;
  const readyCount = Object.values(statuses).filter((s) => s === 'ready').length;

  const setTestStatus = (id: number, status: TestStatus) => {
    setStatuses((prev) => ({ ...prev, [id]: status }));
  };

  const setTestError = (id: number, message: string | null) => {
    setErrors((prev) => ({ ...prev, [id]: message }));
  };

  const runTest1 = async () => {
    setTestStatus(1, 'running');
    setTestError(1, null);
    try {
      await clearPrefixCache();
      const sysPrompt = CACHE_BENCHMARK_PROMPTS[t1PromptSize].content;
      const maxTok = Math.round(clampNum(t1MaxTokens, 16, 64, 32));
      const minSpeedup = clampNum(t1MinSpeedup, 2, 10, 3);
      const greedyCfg = {
        max_tokens: maxTok,
        temperature: 0.0,
        top_k: 40,
        top_p: 0.9,
        use_prefix_cache: true,
      };

      const primaryQuestion = 'In one concise sentence, explain why prefill is compute-bound.';
      const followupQuestion =
        'In one concise sentence, explain why decode is memory-bandwidth-bound.';

      const cold = await sendChatCompletion(
        [
          { role: 'system', content: sysPrompt },
          { role: 'user', content: primaryQuestion },
        ],
        greedyCfg
      );

      const warm = await sendChatCompletion(
        [
          { role: 'system', content: sysPrompt },
          { role: 'user', content: primaryQuestion },
        ],
        greedyCfg
      );

      const followup = await sendChatCompletion(
        [
          { role: 'system', content: sysPrompt },
          { role: 'user', content: followupQuestion },
        ],
        greedyCfg
      );

      const liveMetrics = await fetchMetrics();
      const coldTtft = cold.stats?.ttft_ms ?? 0;
      const warmTtft = warm.stats?.ttft_ms ?? 0;
      const followupTtft = followup.stats?.ttft_ms ?? 0;
      const coldHit = Boolean(cold.stats?.prefix_cache_hit);
      const warmHit = Boolean(warm.stats?.prefix_cache_hit);
      const followupHit = Boolean(followup.stats?.prefix_cache_hit);
      const cachedTokens = warm.stats?.cached_prefix_tokens ?? 0;
      const followupCachedTokens = followup.stats?.cached_prefix_tokens ?? 0;
      const promptTokens = warm.stats?.prompt_tokens ?? cold.stats?.prompt_tokens ?? 0;
      const speedup = warmTtft > 0 ? coldTtft / warmTtft : 0;

      const coldText = cold.choices?.[0]?.message?.content ?? '';
      const warmText = warm.choices?.[0]?.message?.content ?? '';
      const followupText = followup.choices?.[0]?.message?.content ?? '';
      const exactMatch = coldText.length > 0 && coldText === warmText;
      const cloneSafe = followupHit && followupCachedTokens > 0 && followupText.length > 0;

      const passed =
        !coldHit && warmHit && cachedTokens > 0 && exactMatch && cloneSafe && speedup >= minSpeedup;

      setT1Result({
        coldTtftMs: coldTtft,
        warmTtftMs: warmTtft,
        followupTtftMs: followupTtft,
        coldHit,
        warmHit,
        followupHit,
        promptTokens,
        cachedPrefixTokens: cachedTokens,
        speedup,
        minSpeedup,
        cacheMemoryMb: liveMetrics.prefix_cache.memory_mb,
        exactMatch,
        cloneSafe,
        coldText,
        warmText,
      });
      setTestStatus(1, passed ? 'pass' : 'fail');
    } catch (err) {
      setTestError(1, err instanceof Error ? err.message : 'Test 1 failed unexpectedly');
      setTestStatus(1, 'fail');
    } finally {
      await onRefreshTelemetry();
    }
  };

  const runTest2 = async () => {
    setTestStatus(2, 'running');
    setTestError(2, null);
    setHoveredItl(null);
    try {
      const tokens = Math.round(clampNum(t2Tokens, 24, 96, 48));
      const sloMs = clampNum(t2SloMs, 40, 150, 65);
      const temp = clampNum(t2Temp, 0.0, 1.0, 0.2);

      const samples: ItlSample[] = [];
      let stepIdx = 0;
      let totalProbSteps = 0;
      let validProbSteps = 0;
      let finalStats: CompletionStats | undefined;

      await streamChatCompletion(
        [
          {
            role: 'user',
            content:
              'Explain how transformer KV-caching turns quadratic autoregressive decoding into linear work per token, covering memory bandwidth and cache eviction tradeoffs.',
          },
        ],
        {
          max_tokens: tokens,
          temperature: temp,
          top_k: 40,
          top_p: 0.9,
          use_prefix_cache: false,
        },
        {
          onToken: (text, topCandidates, itlMs) => {
            if (topCandidates.length > 0) {
              totalProbSteps += 1;
              if (isValidTop5(topCandidates, true)) {
                validProbSteps += 1;
              }
              if (stepIdx > 0) {
                samples.push({ step: stepIdx, token: text, itlMs });
              }
              stepIdx += 1;
            }
          },
          onFinal: (_reason, stats) => {
            finalStats = stats;
          },
          onStreamError: (msg) => {
            throw new Error(msg);
          },
        }
      );

      const sorted = samples.map((s) => s.itlMs).sort((a, b) => a - b);
      const meanItl = sorted.length > 0 ? sorted.reduce((acc, v) => acc + v, 0) / sorted.length : 0;
      const ttftMs = finalStats?.ttft_ms ?? 0;
      const tpotMs =
        typeof finalStats?.tpot_ms === 'number' && finalStats.tpot_ms > 0
          ? finalStats.tpot_ms
          : meanItl;
      const p50ItlMs = computePercentile(sorted, 0.5);
      const p95ItlMs =
        typeof finalStats?.p95_itl_ms === 'number' && finalStats.p95_itl_ms > 0
          ? finalStats.p95_itl_ms
          : computePercentile(sorted, 0.95);
      const maxItlMs = sorted.length > 0 ? sorted[sorted.length - 1] : 0;
      const decodeTps = finalStats?.decode_tps ?? 0;

      const probsOk = totalProbSteps > 0 && validProbSteps === totalProbSteps;
      const passed = samples.length >= 2 && p95ItlMs <= sloMs && decodeTps > 0 && probsOk;

      setT2Result({
        ttftMs,
        tpotMs,
        p50ItlMs,
        p95ItlMs,
        maxItlMs,
        sloMs,
        decodeTps,
        validProbSteps,
        totalProbSteps,
        samples,
      });
      setTestStatus(2, passed ? 'pass' : 'fail');
    } catch (err) {
      setTestError(2, err instanceof Error ? err.message : 'Test 2 failed unexpectedly');
      setTestStatus(2, 'fail');
    } finally {
      await onRefreshTelemetry();
    }
  };

  const runTest3 = async () => {
    setTestStatus(3, 'running');
    setTestError(3, null);
    try {
      const tokens = Math.round(clampNum(t3Tokens, 16, 48, 24));
      const highTemp = clampNum(t3HighTemp, 0.8, 1.6, 1.2);
      const topK = Math.round(clampNum(t3TopK, 5, 100, 40));
      const topP = clampNum(t3TopP, 0.5, 1.0, 0.95);

      const promptMessages = [
        {
          role: 'user' as const,
          content:
            'Write a vivid, creative metaphor explaining how a KV-cache speeds up a language model.',
        },
      ];

      const greedyCfg = {
        max_tokens: tokens,
        temperature: 0.0,
        top_k: 40,
        top_p: 0.9,
        use_prefix_cache: false,
      };

      let greedy1Text = '';
      let greedySteps = 0;
      let greedyRank1Count = 0;
      let greedyStep0Top1Prob = 0;
      let greedyProbsValid = true;

      await streamChatCompletion(promptMessages, greedyCfg, {
        onToken: (text, topCandidates) => {
          greedy1Text += text;
          if (topCandidates.length > 0) {
            if (greedySteps === 0) {
              greedyStep0Top1Prob = topCandidates[0].prob;
            }
            greedySteps += 1;
            if (!isValidTop5(topCandidates, false)) {
              greedyProbsValid = false;
            }
            if (topCandidates[0].token === text) {
              greedyRank1Count += 1;
            }
          }
        },
        onFinal: () => undefined,
        onStreamError: (msg) => {
          throw new Error(msg);
        },
      });

      const greedy2 = await sendChatCompletion(promptMessages, greedyCfg);
      const greedy2Text = greedy2.choices?.[0]?.message?.content ?? '';
      const exactMatch = greedy1Text.length > 0 && greedy1Text === greedy2Text;

      let stochText = '';
      let stochSteps = 0;
      let stochNonRank1Count = 0;
      let stochStep0Top1Prob = 0;
      let stochProbsValid = true;

      await streamChatCompletion(
        promptMessages,
        {
          max_tokens: tokens,
          temperature: highTemp,
          top_k: topK,
          top_p: topP,
          use_prefix_cache: false,
        },
        {
          onToken: (text, topCandidates) => {
            stochText += text;
            if (topCandidates.length > 0) {
              if (stochSteps === 0) {
                stochStep0Top1Prob = topCandidates[0].prob;
              }
              stochSteps += 1;
              if (!isValidTop5(topCandidates, false)) {
                stochProbsValid = false;
              }
              if (topCandidates[0].token !== text) {
                stochNonRank1Count += 1;
              }
            }
          },
          onFinal: () => undefined,
          onStreamError: (msg) => {
            throw new Error(msg);
          },
        }
      );

      const greedyRank1Rate = greedySteps > 0 ? greedyRank1Count / greedySteps : 0;
      const allTop5Valid = greedyProbsValid && stochProbsValid;
      const step0Flattened = highTemp > 1.0 ? stochStep0Top1Prob <= greedyStep0Top1Prob : true;

      const passed =
        exactMatch &&
        greedySteps > 0 &&
        greedyRank1Rate >= 0.95 &&
        stochSteps > 0 &&
        allTop5Valid &&
        step0Flattened;

      setT3Result({
        highTemp,
        topK,
        topP,
        exactMatch,
        greedySteps,
        greedyRank1Count,
        greedyRank1Rate,
        greedyStep0Top1Prob,
        greedyText: greedy1Text,
        stochSteps,
        stochNonRank1Count,
        stochStep0Top1Prob,
        stochText,
        allTop5Valid,
        step0Flattened,
      });
      setTestStatus(3, passed ? 'pass' : 'fail');
    } catch (err) {
      setTestError(3, err instanceof Error ? err.message : 'Test 3 failed unexpectedly');
      setTestStatus(3, 'fail');
    } finally {
      await onRefreshTelemetry();
    }
  };

  const runTest4 = async () => {
    setTestStatus(4, 'running');
    setTestError(4, null);
    try {
      const code = t4CodeWord.trim() || 'BLUE-42';
      const sysPrompt = CACHE_BENCHMARK_PROMPTS[t4PromptSize].content;
      const maxTok = Math.round(clampNum(t4MaxTokens, 16, 64, 32));
      const cfg = {
        max_tokens: maxTok,
        temperature: 0.0,
        top_k: 40,
        top_p: 0.9,
        use_prefix_cache: true,
      };

      await clearPrefixCache();

      const systemMsg = { role: 'system' as const, content: sysPrompt };
      const user1 = {
        role: 'user' as const,
        content: `Remember this exact verification code: ${code}. Reply with just OK.`,
      };

      const turn1 = await sendChatCompletion([systemMsg, user1], cfg);
      const turn1Text = turn1.choices?.[0]?.message?.content ?? '';
      const assistantTurn1 = turn1Text.trim() ? turn1Text : 'OK';

      const user2 = {
        role: 'user' as const,
        content: 'What exact verification code did I just give you? Reply with only the code.',
      };

      const turn2 = await sendChatCompletion(
        [systemMsg, user1, { role: 'assistant', content: assistantTurn1 }, user2],
        cfg
      );
      const turn2Text = turn2.choices?.[0]?.message?.content ?? '';

      const turn1Hit = Boolean(turn1.stats?.prefix_cache_hit);
      const turn2Hit = Boolean(turn2.stats?.prefix_cache_hit);
      const codeRecalled = turn2Text.toUpperCase().includes(code.toUpperCase());
      const passed = turn2Hit && codeRecalled;

      setT4Result({
        expectedCode: code,
        turn1TtftMs: turn1.stats?.ttft_ms ?? 0,
        turn2TtftMs: turn2.stats?.ttft_ms ?? 0,
        turn1Hit,
        turn2Hit,
        cachedPrefixTokens: turn2.stats?.cached_prefix_tokens ?? 0,
        promptTokens: turn2.stats?.prompt_tokens ?? 0,
        codeRecalled,
        turn2Text,
      });
      setTestStatus(4, passed ? 'pass' : 'fail');
    } catch (err) {
      setTestError(4, err instanceof Error ? err.message : 'Test 4 failed unexpectedly');
      setTestStatus(4, 'fail');
    } finally {
      await onRefreshTelemetry();
    }
  };

  const runTest5 = async () => {
    setTestStatus(5, 'running');
    setTestError(5, null);
    try {
      const cap = Math.round(clampNum(t5HardCap, 4, 32, 12));

      const runA = await sendChatCompletion(
        [{ role: 'user', content: 'Count from 1 to 100 separated by commas.' }],
        {
          max_tokens: cap,
          temperature: 0.0,
          top_k: 40,
          top_p: 0.9,
          use_prefix_cache: false,
        }
      );

      const runB = await sendChatCompletion(
        [{ role: 'user', content: 'Reply with only the single word YES.' }],
        {
          max_tokens: 64,
          temperature: 0.0,
          top_k: 40,
          top_p: 0.9,
          use_prefix_cache: false,
        }
      );

      const runAReason = runA.choices?.[0]?.finish_reason ?? null;
      const runATokens = runA.stats?.decode_tokens ?? 0;
      const runAText = runA.choices?.[0]?.message?.content ?? '';
      const runAPassed = runAReason === 'length' && runATokens === cap;

      const runBReason = runB.choices?.[0]?.finish_reason ?? null;
      const runBTokens = runB.stats?.decode_tokens ?? 0;
      const runBText = runB.choices?.[0]?.message?.content ?? '';
      const runBPassed = runBReason === 'stop' && runBTokens < 64;

      setT5Result({
        hardCap: cap,
        runAReason,
        runATokens,
        runAText,
        runAPassed,
        runBReason,
        runBTokens,
        runBText,
        runBPassed,
      });
      setTestStatus(5, runAPassed && runBPassed ? 'pass' : 'fail');
    } catch (err) {
      setTestError(5, err instanceof Error ? err.message : 'Test 5 failed unexpectedly');
      setTestStatus(5, 'fail');
    } finally {
      await onRefreshTelemetry();
    }
  };

  const runTest6 = async () => {
    setTestStatus(6, 'running');
    setTestError(6, null);
    try {
      const burstTotal = Math.round(clampNum(t6Burst, 6, 12, 8));
      const abortAt = Math.round(clampNum(t6AbortAt, 4, 20, 8));
      const targetMax = 200;

      // Phase 1: Concurrent burst against 5-slot capacity
      setT6Phase(`1/3 Burst: firing ${burstTotal} concurrent requests…`);
      const burstResults = await Promise.all(
        Array.from({ length: burstTotal }, (_, idx) => runBurstRequest(idx + 1, 48))
      );

      const chips: BurstChip[] = burstResults.map((r, idx) => ({
        slot: idx + 1,
        status: r.status,
        retryAfter: r.retryAfter,
        latencyMs: r.latencyMs,
      }));

      const okCount = chips.filter((c) => c.status === 200).length;
      const shedChips = chips.filter((c) => c.status === 429);
      const shedCount = shedChips.length;
      const error5xxCount = chips.filter((c) => c.status >= 500).length;
      const otherErrCount = chips.filter(
        (c) => c.status !== 200 && c.status !== 429 && c.status < 500
      ).length;
      const allShedHaveRetryAfter = shedChips.every((c) => Boolean(c.retryAfter));

      const burstPassed =
        error5xxCount === 0 &&
        otherErrCount === 0 &&
        shedCount >= 1 &&
        okCount <= 5 &&
        allShedHaveRetryAfter;

      // Phase 2: Mid-stream cancel of 200-token stream after K tokens
      setT6Phase(`2/3 Cancel: streaming ${targetMax} tok, aborting at ${abortAt}…`);
      const beforeMetrics = await fetchMetrics();
      const cancelledBefore = beforeMetrics.scheduler.cancelled;

      const controller = new AbortController();
      const cancelStart = performance.now();
      let tokenCount = 0;
      let capturedText = '';
      let clientAborted = false;

      try {
        await streamChatCompletion(
          [
            {
              role: 'user',
              content:
                'Write a detailed numbered list of 20 best practices for running local LLMs on Apple Silicon.',
            },
          ],
          {
            max_tokens: targetMax,
            temperature: 0.4,
            top_k: 40,
            top_p: 0.9,
            use_prefix_cache: false,
          },
          {
            onToken: (text) => {
              tokenCount += 1;
              capturedText += text;
              if (tokenCount >= abortAt && !clientAborted) {
                clientAborted = true;
                controller.abort();
              }
            },
            onFinal: () => undefined,
            onStreamError: (msg) => {
              throw new Error(msg);
            },
          },
          controller.signal
        );
      } catch (err) {
        if (!(err instanceof DOMException && err.name === 'AbortError')) {
          throw err;
        }
      }

      const elapsedMs = Math.round(performance.now() - cancelStart);

      let cancelledAfter = cancelledBefore;
      for (const delay of [450, 350, 400]) {
        await new Promise((resolve) => window.setTimeout(resolve, delay));
        const afterMetrics = await fetchMetrics();
        cancelledAfter = afterMetrics.scheduler.cancelled;
        if (cancelledAfter > cancelledBefore) break;
      }

      const cancelledDelta = cancelledAfter - cancelledBefore;
      const cancelPassed = clientAborted && tokenCount < targetMax && cancelledDelta >= 1;

      // Phase 3: 422 Input validation guard
      setT6Phase('3/3 Guard: sending 3 malformed payloads…');
      const malformedSpecs: Array<{ label: string; payload: unknown }> = [
        {
          label: 'Blank prompt',
          payload: { messages: [{ role: 'user', content: '   ' }], max_tokens: 16 },
        },
        {
          label: 'Invalid role',
          payload: { messages: [{ role: 'admin', content: 'hello' }], max_tokens: 16 },
        },
        {
          label: 'Temp > 2',
          payload: {
            messages: [{ role: 'user', content: 'hello' }],
            temperature: 2.5,
            max_tokens: 16,
          },
        },
      ];

      const guardResponses = await Promise.all(
        malformedSpecs.map((spec) => postRawChatPayload(spec.payload))
      );

      const guardProbes: GuardProbe[] = malformedSpecs.map((spec, idx) => ({
        label: spec.label,
        status: guardResponses[idx].status,
        latencyMs: guardResponses[idx].latencyMs,
        detail: guardResponses[idx].detail,
      }));

      const guardPassed = guardProbes.every((probe) => probe.status === 422);
      const passed = burstPassed && cancelPassed && guardPassed;

      setT6Result({
        burstTotal,
        okCount,
        shedCount,
        error5xxCount,
        otherErrCount,
        allShedHaveRetryAfter,
        chips,
        abortedAtTokens: tokenCount,
        targetMaxTokens: targetMax,
        cancelledBefore,
        cancelledAfter,
        cancelledDelta,
        elapsedMs,
        capturedText,
        guardProbes,
      });
      setTestStatus(6, passed ? 'pass' : 'fail');
    } catch (err) {
      setTestError(6, err instanceof Error ? err.message : 'Test 6 failed unexpectedly');
      setTestStatus(6, 'fail');
    } finally {
      setT6Phase('');
      await onRefreshTelemetry();
    }
  };

  const runSingle = async (runner: () => Promise<void>) => {
    if (busyRef.current || !connected) return;
    busyRef.current = true;
    try {
      await runner();
    } finally {
      busyRef.current = false;
    }
  };

  const handleRunAll = async () => {
    if (busyRef.current || !connected) return;
    busyRef.current = true;
    setRunningAll(true);
    try {
      await runTest1();
      await runTest2();
      await runTest3();
      await runTest4();
      await runTest5();
      await runTest6();
    } finally {
      setRunningAll(false);
      busyRef.current = false;
    }
  };

  const handleReset = () => {
    if (anyRunning) return;
    setStatuses(INITIAL_STATUSES);
    setErrors({});
    setT1Result(null);
    setT2Result(null);
    setHoveredItl(null);
    setT3Result(null);
    setT4Result(null);
    setT5Result(null);
    setT6Result(null);
    setT6Phase('');
  };

  const t2ChartMaxMs = t2Result
    ? Math.max(t2Result.maxItlMs * 1.15, t2Result.sloMs * 1.2, 10)
    : 100;
  const t2SloBottomPct = t2Result
    ? Math.min(96, Math.max(4, (t2Result.sloMs / t2ChartMaxMs) * 100))
    : 50;

  return (
    <div className="page-container tests-page">
      <header className="suite-header">
        <div className="suite-header-copy">
          <h1 className="suite-title">Tests</h1>
        </div>

        <div className="suite-header-controls">
          <div className="tally-group" aria-label="Test counts">
            <span className="badge badge-pass tabular">{passedCount} Passed</span>
            <span className="badge badge-fail tabular">{failedCount} Failed</span>
            <span className="badge badge-neutral tabular">{readyCount} Ready</span>
          </div>

          <div className="suite-btn-group">
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => void handleRunAll()}
              disabled={!connected || anyRunning}
            >
              {runningAll ? 'Running…' : 'Run All 6 Tests'}
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={handleReset}
              disabled={anyRunning}
            >
              Reset
            </button>
          </div>
        </div>
      </header>

      {!connected && (
        <div className="offline-banner" role="alert">
          The backend is offline on{' '}
          <code className="inline-mono" translate="no">
            127.0.0.1:8000
          </code>
          . Start the native Mac server to run live tests.
        </div>
      )}

      <div className="test-stack">
        {/* Test 1 — Prefix KV-Cache: Speedup & Exact Match */}
        <section className="test-panel" aria-labelledby="test-1-title">
          <div className="test-panel-head">
            <div className="test-head-copy">
              <div className="test-title-group">
                <span className="test-num tabular">Test 1</span>
                <h2 id="test-1-title" className="test-title">
                  Prefix KV-Cache: Speedup &amp; Exact Match
                </h2>
                <InfoTip
                  label="Test 1 — Prefix KV-Cache"
                  text="Runs the same long system prompt cold, then warm at T=0, then a new question. Example pass: warm reply is identical, 10x+ faster, and follow-up still hits cache."
                />
              </div>
              <p className="test-summary">
                Reusing a system prompt cuts TTFT with zero output drift.
              </p>
            </div>
            <div className="test-head-actions">
              <span className={`badge ${statusBadgeClass(statuses[1])}`}>
                {statusLabel(statuses[1])}
              </span>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => void runSingle(runTest1)}
                disabled={!connected || anyRunning}
              >
                {statuses[1] === 'running' ? 'Running…' : 'Run'}
              </button>
            </div>
          </div>

          <div className="tune-row" aria-label="Test 1 parameters">
            <div className="tune-field">
              <label htmlFor="t1-prompt-size">Prompt size</label>
              <select
                id="t1-prompt-size"
                className="select-control"
                value={t1PromptSize}
                disabled={anyRunning}
                onChange={(e) => setT1PromptSize(e.target.value as '450' | '900' | '1300')}
              >
                <option value="450">~450 tok</option>
                <option value="900">~900 tok</option>
                <option value="1300">~1,300 tok</option>
              </select>
            </div>

            <div className="tune-field">
              <label htmlFor="t1-max-tokens">Max tokens</label>
              <input
                id="t1-max-tokens"
                type="number"
                inputMode="numeric"
                min={16}
                max={64}
                step={8}
                className="input-control tabular"
                value={t1MaxTokens}
                disabled={anyRunning}
                onChange={(e) => setT1MaxTokens(parseIntOr(e.target.value, 32))}
              />
            </div>

            <div className="tune-field">
              <label htmlFor="t1-min-speedup">Min speedup</label>
              <input
                id="t1-min-speedup"
                type="number"
                inputMode="decimal"
                min={2}
                max={10}
                step={0.5}
                className="input-control tabular"
                value={t1MinSpeedup}
                disabled={anyRunning}
                onChange={(e) => setT1MinSpeedup(parseFloatOr(e.target.value, 3))}
              />
            </div>
          </div>

          <div className="evidence-area" aria-live="polite">
            {statuses[1] === 'running' && (
              <p className="evidence-status">Running Cold (MISS) → Warm (HIT) → Follow-up…</p>
            )}
            {errors[1] && <p className="evidence-error">{errors[1]}</p>}
            {t1Result && (
              <div className="evidence-body">
                <div className="bar-compare">
                  {(() => {
                    const maxTtft = Math.max(t1Result.coldTtftMs, t1Result.warmTtftMs, 1);
                    const coldPct = Math.max(3, Math.min(100, (t1Result.coldTtftMs / maxTtft) * 100));
                    const warmPct = Math.max(3, Math.min(100, (t1Result.warmTtftMs / maxTtft) * 100));
                    return (
                      <>
                        <div className="bar-row">
                          <span className="bar-label">
                            Cold ({t1Result.coldHit ? 'HIT' : 'MISS'})
                          </span>
                          <div className="bar-track">
                            <div
                              className={`bar-fill ${t1Result.coldHit ? 'bar-fill-warn' : 'bar-fill-muted'}`}
                              style={{ width: `${coldPct}%` }}
                            />
                          </div>
                          <span className="bar-val tabular">{formatMs(t1Result.coldTtftMs)}</span>
                        </div>
                        <div className="bar-row">
                          <span className="bar-label">
                            Warm ({t1Result.warmHit ? 'HIT' : 'MISS'})
                          </span>
                          <div className="bar-track">
                            <div
                              className={`bar-fill ${t1Result.warmHit ? 'bar-fill-pass' : 'bar-fill-warn'}`}
                              style={{ width: `${warmPct}%` }}
                            />
                          </div>
                          <span className="bar-val tabular">{formatMs(t1Result.warmTtftMs)}</span>
                        </div>
                      </>
                    );
                  })()}
                </div>

                <div className="evidence-metrics tabular">
                  <span className={`badge ${t1Result.exactMatch ? 'badge-pass' : 'badge-fail'}`}>
                    {t1Result.exactMatch ? 'Exact match' : 'Output drift'}
                  </span>
                  <span className={`badge ${t1Result.cloneSafe ? 'badge-pass' : 'badge-fail'}`}>
                    {t1Result.cloneSafe
                      ? `Clone safe · ${formatMs(t1Result.followupTtftMs)}`
                      : 'Follow-up MISS'}
                  </span>
                  <span
                    className={`badge ${
                      t1Result.speedup >= t1Result.minSpeedup ? 'badge-pass' : 'badge-fail'
                    }`}
                  >
                    {formatOneDecimal(t1Result.speedup)}x
                    {t1Result.speedup < t1Result.minSpeedup
                      ? ` (< ${formatOneDecimal(t1Result.minSpeedup)}x)`
                      : ''}
                  </span>
                  <span>
                    Skipped: {formatInt(t1Result.cachedPrefixTokens)} /{' '}
                    {formatInt(t1Result.promptTokens)} tok
                  </span>
                  <span>Cache: {formatOneDecimal(t1Result.cacheMemoryMb)}&nbsp;MB</span>
                </div>

                {t1Result.exactMatch ? (
                  <div className="snippet-box">
                    <span className="snippet-label">Matched output: </span>
                    <span className="snippet-text">{t1Result.warmText || '—'}</span>
                  </div>
                ) : (
                  <div className="compare-grid">
                    <div className="compare-box">
                      <div className="compare-box-head">
                        <span>Cold (MISS)</span>
                      </div>
                      <p className="compare-text">{t1Result.coldText || '—'}</p>
                    </div>
                    <div className="compare-box">
                      <div className="compare-box-head">
                        <span>Warm (HIT)</span>
                      </div>
                      <p className="compare-text">{t1Result.warmText || '—'}</p>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        </section>

        {/* Test 2 — Decode Latency & ITL Jitter */}
        <section className="test-panel" aria-labelledby="test-2-title">
          <div className="test-panel-head">
            <div className="test-head-copy">
              <div className="test-title-group">
                <span className="test-num tabular">Test 2</span>
                <h2 id="test-2-title" className="test-title">
                  Decode Latency &amp; ITL Jitter
                </h2>
                <InfoTip
                  label="Test 2 — Decode Latency & ITL Jitter"
                  text="Streams tokens live and plots how many ms each step takes. Example pass: steady ~28 ms bars with p95 under your SLO target and valid probabilities."
                />
              </div>
              <p className="test-summary">
                Measures TTFT, TPOT, and per-token step latency (ITL) against an SLO.
              </p>
            </div>
            <div className="test-head-actions">
              <span className={`badge ${statusBadgeClass(statuses[2])}`}>
                {statusLabel(statuses[2])}
              </span>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => void runSingle(runTest2)}
                disabled={!connected || anyRunning}
              >
                {statuses[2] === 'running' ? 'Running…' : 'Run'}
              </button>
            </div>
          </div>

          <div className="tune-row" aria-label="Test 2 parameters">
            <div className="tune-field">
              <label htmlFor="t2-tokens">Tokens</label>
              <input
                id="t2-tokens"
                type="number"
                inputMode="numeric"
                min={24}
                max={96}
                step={8}
                className="input-control tabular"
                value={t2Tokens}
                disabled={anyRunning}
                onChange={(e) => setT2Tokens(parseIntOr(e.target.value, 48))}
              />
            </div>

            <div className="tune-field">
              <label htmlFor="t2-slo">p95 ITL SLO (ms)</label>
              <input
                id="t2-slo"
                type="number"
                inputMode="numeric"
                min={40}
                max={150}
                step={5}
                className="input-control tabular"
                value={t2SloMs}
                disabled={anyRunning}
                onChange={(e) => setT2SloMs(parseIntOr(e.target.value, 65))}
              />
            </div>

            <div className="tune-field">
              <label htmlFor="t2-temp">Temp</label>
              <input
                id="t2-temp"
                type="number"
                inputMode="decimal"
                min={0}
                max={1}
                step={0.1}
                className="input-control tabular"
                value={t2Temp}
                disabled={anyRunning}
                onChange={(e) => setT2Temp(parseFloatOr(e.target.value, 0.2))}
              />
            </div>
          </div>

          <div className="evidence-area" aria-live="polite">
            {statuses[2] === 'running' && (
              <p className="evidence-status">Streaming {t2Tokens} tokens and measuring ITL…</p>
            )}
            {errors[2] && <p className="evidence-error">{errors[2]}</p>}
            {t2Result && (
              <div className="evidence-body">
                <dl className="latency-strip tabular" aria-label="Latency profile metrics">
                  <div className="latency-cell">
                    <dt>TTFT</dt>
                    <dd>{formatMs(t2Result.ttftMs)}</dd>
                  </div>
                  <div className="latency-cell">
                    <dt>TPOT</dt>
                    <dd>{formatMs(t2Result.tpotMs)}</dd>
                  </div>
                  <div className="latency-cell">
                    <dt>p50 ITL</dt>
                    <dd>{formatMs(t2Result.p50ItlMs)}</dd>
                  </div>
                  <div className="latency-cell">
                    <dt>p95 ITL</dt>
                    <dd
                      className={t2Result.p95ItlMs <= t2Result.sloMs ? 'val-pass' : 'val-fail'}
                    >
                      {formatMs(t2Result.p95ItlMs)}
                    </dd>
                  </div>
                  <div className="latency-cell">
                    <dt>Max ITL</dt>
                    <dd>{formatMs(t2Result.maxItlMs)}</dd>
                  </div>
                </dl>

                <div className="evidence-metrics tabular">
                  <span
                    className={`badge ${
                      t2Result.p95ItlMs <= t2Result.sloMs ? 'badge-pass' : 'badge-fail'
                    }`}
                  >
                    SLO &lt;= {formatInt(t2Result.sloMs)} ms
                  </span>
                  <span
                    className={`badge ${
                      t2Result.validProbSteps === t2Result.totalProbSteps &&
                      t2Result.totalProbSteps > 0
                        ? 'badge-pass'
                        : 'badge-fail'
                    }`}
                  >
                    Top-5: {t2Result.validProbSteps}/{t2Result.totalProbSteps} valid
                  </span>
                  <span>Decode: {formatTps(t2Result.decodeTps)} tok/s</span>
                </div>

                {t2Result.samples.length > 0 && (
                  <div className="itl-chart-card">
                    <div className="itl-chart-head">
                      <span className="itl-chart-title tabular">
                        Per-token ITL ({t2Result.samples.length} steps)
                      </span>
                      <span className="itl-chart-readout tabular">
                        {hoveredItl ? (
                          <>
                            Step #{hoveredItl.step}: {hoveredItl.itlMs.toFixed(1)} ms{' '}
                            <span className="itl-readout-tok" translate="no">
                              {visualizeToken(hoveredItl.token)}
                            </span>
                          </>
                        ) : (
                          `Hover a bar · SLO ${formatInt(t2Result.sloMs)} ms`
                        )}
                      </span>
                    </div>

                    <div
                      className="itl-chart-plot"
                      role="img"
                      aria-label={`Per-token ITL bar chart across ${t2Result.samples.length} tokens with ${formatInt(t2Result.sloMs)} ms SLO line`}
                    >
                      <div
                        className="itl-slo-line"
                        style={{ bottom: `${t2SloBottomPct}%` }}
                        aria-hidden="true"
                      >
                        <span className="itl-slo-label tabular">
                          SLO {formatInt(t2Result.sloMs)} ms
                        </span>
                      </div>

                      <div className="itl-bars">
                        {t2Result.samples.map((sample) => {
                          const heightPct = Math.max(
                            3,
                            Math.min(100, (sample.itlMs / t2ChartMaxMs) * 100)
                          );
                          const isSpike = sample.itlMs > t2Result.sloMs;
                          const isHovered = hoveredItl?.step === sample.step;
                          return (
                            <div
                              key={sample.step}
                              className="itl-bar-col"
                              title={`Step #${sample.step}: ${sample.itlMs.toFixed(1)} ms`}
                              onMouseEnter={() => setHoveredItl(sample)}
                              onMouseLeave={() => setHoveredItl(null)}
                            >
                              <div
                                className={`itl-bar ${isSpike ? 'is-spike' : ''} ${
                                  isHovered ? 'is-hovered' : ''
                                }`}
                                style={{ height: `${heightPct}%` }}
                              />
                            </div>
                          );
                        })}
                      </div>
                    </div>

                    <div className="itl-chart-axis tabular">
                      <span>Step 1</span>
                      <span>0 – {formatInt(t2ChartMaxMs)} ms</span>
                      <span>Step {t2Result.samples[t2Result.samples.length - 1].step}</span>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        </section>

        {/* Test 3 — Sampling Math: Greedy vs High Temp */}
        <section className="test-panel" aria-labelledby="test-3-title">
          <div className="test-panel-head">
            <div className="test-head-copy">
              <div className="test-title-group">
                <span className="test-num tabular">Test 3</span>
                <h2 id="test-3-title" className="test-title">
                  Sampling Math: Greedy vs High Temp
                </h2>
                <InfoTip
                  label="Test 3 — Sampling Math"
                  text="Checks T=0 gives the exact same reply twice, then runs higher temp (e.g. 1.2) to prove top-word confidence drops and other words get picked."
                />
              </div>
              <p className="test-summary">
                Verifies T=0 determinism and Step-0 softmax flattening at higher temp.
              </p>
            </div>
            <div className="test-head-actions">
              <span className={`badge ${statusBadgeClass(statuses[3])}`}>
                {statusLabel(statuses[3])}
              </span>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => void runSingle(runTest3)}
                disabled={!connected || anyRunning}
              >
                {statuses[3] === 'running' ? 'Running…' : 'Run'}
              </button>
            </div>
          </div>

          <div className="tune-row" aria-label="Test 3 parameters">
            <div className="tune-field">
              <label htmlFor="t3-tokens">Tokens</label>
              <input
                id="t3-tokens"
                type="number"
                inputMode="numeric"
                min={16}
                max={48}
                step={4}
                className="input-control tabular"
                value={t3Tokens}
                disabled={anyRunning}
                onChange={(e) => setT3Tokens(parseIntOr(e.target.value, 24))}
              />
            </div>

            <div className="tune-field">
              <label htmlFor="t3-high-temp">High temp</label>
              <input
                id="t3-high-temp"
                type="number"
                inputMode="decimal"
                min={0.8}
                max={1.6}
                step={0.1}
                className="input-control tabular"
                value={t3HighTemp}
                disabled={anyRunning}
                onChange={(e) => setT3HighTemp(parseFloatOr(e.target.value, 1.2))}
              />
            </div>

            <div className="tune-field">
              <label htmlFor="t3-topk">Top-K</label>
              <input
                id="t3-topk"
                type="number"
                inputMode="numeric"
                min={5}
                max={100}
                step={5}
                className="input-control tabular"
                value={t3TopK}
                disabled={anyRunning}
                onChange={(e) => setT3TopK(parseIntOr(e.target.value, 40))}
              />
            </div>

            <div className="tune-field">
              <label htmlFor="t3-topp">Top-P</label>
              <input
                id="t3-topp"
                type="number"
                inputMode="decimal"
                min={0.5}
                max={1.0}
                step={0.05}
                className="input-control tabular"
                value={t3TopP}
                disabled={anyRunning}
                onChange={(e) => setT3TopP(parseFloatOr(e.target.value, 0.95))}
              />
            </div>
          </div>

          <div className="evidence-area" aria-live="polite">
            {statuses[3] === 'running' && (
              <p className="evidence-status">
                Running 2× greedy (T=0.0) then stochastic (T={formatOneDecimal(t3HighTemp)})…
              </p>
            )}
            {errors[3] && <p className="evidence-error">{errors[3]}</p>}
            {t3Result && (
              <div className="evidence-body">
                <div className="compare-grid">
                  <div className="compare-box">
                    <div className="compare-box-head">
                      <span>Greedy (T=0.0)</span>
                      <span
                        className={`badge ${t3Result.exactMatch ? 'badge-pass' : 'badge-fail'}`}
                      >
                        {t3Result.exactMatch ? 'Exact match' : 'Mismatch'}
                      </span>
                    </div>
                    <div className="compare-metrics tabular">
                      <span>
                        Rank-#1: {formatPercent(t3Result.greedyRank1Rate)} (
                        {t3Result.greedyRank1Count}/{t3Result.greedySteps})
                      </span>
                      <span>Step-0 Top-1: {formatPercent(t3Result.greedyStep0Top1Prob)}</span>
                    </div>
                    <p className="compare-text">{t3Result.greedyText || '—'}</p>
                  </div>

                  <div className="compare-box">
                    <div className="compare-box-head">
                      <span>
                        Stochastic (T={formatOneDecimal(t3Result.highTemp)}, K={t3Result.topK}, P=
                        {formatTwoDecimal(t3Result.topP)})
                      </span>
                      <span
                        className={`badge ${
                          !t3Result.allTop5Valid || !t3Result.step0Flattened
                            ? 'badge-fail'
                            : t3Result.stochStep0Top1Prob < t3Result.greedyStep0Top1Prob
                              ? 'badge-pass'
                              : 'badge-neutral'
                        }`}
                      >
                        {!t3Result.allTop5Valid
                          ? 'Invalid probs'
                          : !t3Result.step0Flattened
                            ? 'Step-0 not flattened'
                            : `Step-0: ${formatPercent(t3Result.greedyStep0Top1Prob)} → ${formatPercent(t3Result.stochStep0Top1Prob)}`}
                      </span>
                    </div>
                    <div className="compare-metrics tabular">
                      <span>
                        Non-#1 picks: {t3Result.stochNonRank1Count}/{t3Result.stochSteps}
                      </span>
                      <span>Step-0 Top-1: {formatPercent(t3Result.stochStep0Top1Prob)}</span>
                    </div>
                    <p className="compare-text">{t3Result.stochText || '—'}</p>
                  </div>
                </div>
              </div>
            )}
          </div>
        </section>

        {/* Test 4 — Multi-Turn Context & Prefix Isolation */}
        <section className="test-panel" aria-labelledby="test-4-title">
          <div className="test-panel-head">
            <div className="test-head-copy">
              <div className="test-title-group">
                <span className="test-num tabular">Test 4</span>
                <h2 id="test-4-title" className="test-title">
                  Multi-Turn Context &amp; Prefix Isolation
                </h2>
                <InfoTip
                  label="Test 4 — Multi-Turn Context & Prefix Isolation"
                  text="Tells the model a secret code (e.g. BLUE-42) in Turn 1, then asks for it in Turn 2. Passes if Turn 2 remembers the code AND reuses the cached system prompt."
                />
              </div>
              <p className="test-summary">
                Checks memory recall across turns while reusing the cached system prefix.
              </p>
            </div>
            <div className="test-head-actions">
              <span className={`badge ${statusBadgeClass(statuses[4])}`}>
                {statusLabel(statuses[4])}
              </span>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => void runSingle(runTest4)}
                disabled={!connected || anyRunning}
              >
                {statuses[4] === 'running' ? 'Running…' : 'Run'}
              </button>
            </div>
          </div>

          <div className="tune-row" aria-label="Test 4 parameters">
            <div className="tune-field">
              <label htmlFor="t4-code-word">Code word</label>
              <input
                id="t4-code-word"
                type="text"
                maxLength={32}
                placeholder="BLUE-42"
                className="input-control input-control-code"
                value={t4CodeWord}
                disabled={anyRunning}
                onChange={(e) => setT4CodeWord(e.target.value)}
              />
            </div>

            <div className="tune-field">
              <label htmlFor="t4-prompt-size">Prompt size</label>
              <select
                id="t4-prompt-size"
                className="select-control"
                value={t4PromptSize}
                disabled={anyRunning}
                onChange={(e) => setT4PromptSize(e.target.value as '450' | '900')}
              >
                <option value="450">~450 tok</option>
                <option value="900">~900 tok</option>
              </select>
            </div>

            <div className="tune-field">
              <label htmlFor="t4-max-tokens">Max tokens</label>
              <input
                id="t4-max-tokens"
                type="number"
                inputMode="numeric"
                min={16}
                max={64}
                step={8}
                className="input-control tabular"
                value={t4MaxTokens}
                disabled={anyRunning}
                onChange={(e) => setT4MaxTokens(parseIntOr(e.target.value, 32))}
              />
            </div>
          </div>

          <div className="evidence-area" aria-live="polite">
            {statuses[4] === 'running' && (
              <p className="evidence-status">Clearing cache and running Turn 1 → Turn 2…</p>
            )}
            {errors[4] && <p className="evidence-error">{errors[4]}</p>}
            {t4Result && (
              <div className="evidence-body">
                <div className="bar-compare">
                  {(() => {
                    const maxTtft = Math.max(t4Result.turn1TtftMs, t4Result.turn2TtftMs, 1);
                    const t1Pct = Math.max(3, Math.min(100, (t4Result.turn1TtftMs / maxTtft) * 100));
                    const t2Pct = Math.max(3, Math.min(100, (t4Result.turn2TtftMs / maxTtft) * 100));
                    return (
                      <>
                        <div className="bar-row">
                          <span className="bar-label">
                            Turn 1 ({t4Result.turn1Hit ? 'HIT' : 'MISS'})
                          </span>
                          <div className="bar-track">
                            <div
                              className="bar-fill bar-fill-muted"
                              style={{ width: `${t1Pct}%` }}
                            />
                          </div>
                          <span className="bar-val tabular">{formatMs(t4Result.turn1TtftMs)}</span>
                        </div>
                        <div className="bar-row">
                          <span className="bar-label">
                            Turn 2 ({t4Result.turn2Hit ? 'HIT' : 'MISS'})
                          </span>
                          <div className="bar-track">
                            <div
                              className={`bar-fill ${t4Result.turn2Hit ? 'bar-fill-pass' : 'bar-fill-warn'}`}
                              style={{ width: `${t2Pct}%` }}
                            />
                          </div>
                          <span className="bar-val tabular">{formatMs(t4Result.turn2TtftMs)}</span>
                        </div>
                      </>
                    );
                  })()}
                </div>

                <div className="evidence-metrics tabular">
                  <span className={`badge ${t4Result.turn2Hit ? 'badge-pass' : 'badge-fail'}`}>
                    {t4Result.turn2Hit ? 'Cache HIT' : 'Cache MISS'}
                  </span>
                  <span className={`badge ${t4Result.codeRecalled ? 'badge-pass' : 'badge-fail'}`}>
                    {t4Result.codeRecalled
                      ? 'Code recalled'
                      : `Code missed (${t4Result.expectedCode})`}
                  </span>
                  <span>
                    Turn 1 TTFT: {formatMs(t4Result.turn1TtftMs)} → Turn 2:{' '}
                    {formatMs(t4Result.turn2TtftMs)}
                  </span>
                  <span>
                    Prefix: {formatInt(t4Result.cachedPrefixTokens)} /{' '}
                    {formatInt(t4Result.promptTokens)} tok
                  </span>
                </div>

                <div className="snippet-box">
                  <span className="snippet-label">Turn 2 output: </span>
                  <span className="snippet-text">{t4Result.turn2Text || '—'}</span>
                </div>
              </div>
            )}
          </div>
        </section>

        {/* Test 5 — Decode Loop Bounds (max_tokens & EOS) */}
        <section className="test-panel" aria-labelledby="test-5-title">
          <div className="test-panel-head">
            <div className="test-head-copy">
              <div className="test-title-group">
                <span className="test-num tabular">Test 5</span>
                <h2 id="test-5-title" className="test-title">
                  Decode Loop Bounds (<code className="inline-mono" translate="no">max_tokens</code>{' '}
                  &amp; EOS)
                </h2>
                <InfoTip
                  label="Test 5 — Decode Loop Bounds"
                  text="Run A stops a long counting prompt at exactly your cap (e.g. 12 tokens, reason: length). Run B asks for 1 word and checks it stops early on its own (reason: stop)."
                />
              </div>
              <p className="test-summary">
                Proves the decode loop stops at exact max_tokens or natural EOS.
              </p>
            </div>
            <div className="test-head-actions">
              <span className={`badge ${statusBadgeClass(statuses[5])}`}>
                {statusLabel(statuses[5])}
              </span>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => void runSingle(runTest5)}
                disabled={!connected || anyRunning}
              >
                {statuses[5] === 'running' ? 'Running…' : 'Run'}
              </button>
            </div>
          </div>

          <div className="tune-row" aria-label="Test 5 parameters">
            <div className="tune-field">
              <label htmlFor="t5-hard-cap">Hard cap (max_tokens)</label>
              <input
                id="t5-hard-cap"
                type="number"
                inputMode="numeric"
                min={4}
                max={32}
                step={2}
                className="input-control tabular"
                value={t5HardCap}
                disabled={anyRunning}
                onChange={(e) => setT5HardCap(parseIntOr(e.target.value, 12))}
              />
            </div>
          </div>

          <div className="evidence-area" aria-live="polite">
            {statuses[5] === 'running' && (
              <p className="evidence-status">Running Run A (hard cap) and Run B (natural EOS)…</p>
            )}
            {errors[5] && <p className="evidence-error">{errors[5]}</p>}
            {t5Result && (
              <div className="evidence-body">
                <div className="compare-grid">
                  <div className="compare-box">
                    <div className="compare-box-head">
                      <span>Run A · Hard cap</span>
                      <span
                        className={`badge tabular ${
                          t5Result.runAPassed ? 'badge-pass' : 'badge-fail'
                        }`}
                      >
                        finish: {t5Result.runAReason ?? 'null'} · {t5Result.runATokens}/
                        {t5Result.hardCap} tok
                      </span>
                    </div>
                    <p className="compare-text">{t5Result.runAText || '—'}</p>
                  </div>

                  <div className="compare-box">
                    <div className="compare-box-head">
                      <span>Run B · Natural EOS</span>
                      <span
                        className={`badge tabular ${
                          t5Result.runBPassed ? 'badge-pass' : 'badge-fail'
                        }`}
                      >
                        finish: {t5Result.runBReason ?? 'null'} · {t5Result.runBTokens}/64 tok
                      </span>
                    </div>
                    <p className="compare-text">{t5Result.runBText || '—'}</p>
                  </div>
                </div>
              </div>
            )}
          </div>
        </section>

        {/* Test 6 — Resilience: 429 Load Shed, Cancel & 422 Guard */}
        <section className="test-panel" aria-labelledby="test-6-title">
          <div className="test-panel-head">
            <div className="test-head-copy">
              <div className="test-title-group">
                <span className="test-num tabular">Test 6</span>
                <h2 id="test-6-title" className="test-title">
                  Resilience: 429 Load Shed, Cancel &amp; 422 Guard
                </h2>
                <InfoTip
                  label="Test 6 — Resilience"
                  text="Sends a burst (e.g. 8 requests vs 5-slot limit -> 3 get HTTP 429), aborts a live stream (GPU stops early), and sends 3 broken inputs (all rejected with HTTP 422)."
                />
              </div>
              <p className="test-summary">
                Verifies burst 429 shedding, mid-stream GPU cancel, and 422 input validation.
              </p>
            </div>
            <div className="test-head-actions">
              <span className={`badge ${statusBadgeClass(statuses[6])}`}>
                {statusLabel(statuses[6])}
              </span>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => void runSingle(runTest6)}
                disabled={!connected || anyRunning}
              >
                {statuses[6] === 'running' ? 'Running…' : 'Run'}
              </button>
            </div>
          </div>

          <div className="tune-row" aria-label="Test 6 parameters">
            <div className="tune-field">
              <label htmlFor="t6-burst">Burst</label>
              <input
                id="t6-burst"
                type="number"
                inputMode="numeric"
                min={6}
                max={12}
                step={1}
                className="input-control tabular"
                value={t6Burst}
                disabled={anyRunning}
                onChange={(e) => setT6Burst(parseIntOr(e.target.value, 8))}
              />
            </div>

            <div className="tune-field">
              <label htmlFor="t6-abort-at">Abort at (tok)</label>
              <input
                id="t6-abort-at"
                type="number"
                inputMode="numeric"
                min={4}
                max={20}
                step={2}
                className="input-control tabular"
                value={t6AbortAt}
                disabled={anyRunning}
                onChange={(e) => setT6AbortAt(parseIntOr(e.target.value, 8))}
              />
            </div>
          </div>

          <div className="evidence-area" aria-live="polite">
            {statuses[6] === 'running' && (
              <p className="evidence-status">
                {t6Phase || 'Running burst 429, stream cancel, and 422 validation guard…'}
              </p>
            )}
            {errors[6] && <p className="evidence-error">{errors[6]}</p>}
            {t6Result && (
              <div className="evidence-body">
                <div className="resilience-strip">
                  {/* Part 1: Burst */}
                  <div className="sub-evidence-card">
                    <div className="sub-evidence-head">
                      <span className="sub-evidence-title">Burst</span>
                      <div className="sub-evidence-pills tabular">
                        <span className="badge badge-pass">{t6Result.okCount}× 200</span>
                        <span
                          className={`badge ${t6Result.shedCount >= 1 ? 'badge-warn' : 'badge-fail'}`}
                        >
                          {t6Result.shedCount}× 429
                        </span>
                        <span
                          className={`badge ${
                            t6Result.error5xxCount === 0 ? 'badge-neutral' : 'badge-fail'
                          }`}
                        >
                          {t6Result.error5xxCount}× 5xx
                        </span>
                        {t6Result.otherErrCount > 0 && (
                          <span className="badge badge-fail">
                            {t6Result.otherErrCount}× err
                          </span>
                        )}
                        {t6Result.shedCount > 0 && (
                          <span
                            className={`badge ${
                              t6Result.allShedHaveRetryAfter ? 'badge-pass' : 'badge-fail'
                            }`}
                          >
                            {t6Result.allShedHaveRetryAfter ? 'Retry-After OK' : 'No Retry-After'}
                          </span>
                        )}
                      </div>
                    </div>

                    <div className="burst-chip-row tabular" role="list" aria-label="Burst responses">
                      {t6Result.chips.map((chip) => {
                        const cls =
                          chip.status === 200
                            ? 'burst-chip-ok'
                            : chip.status === 429
                              ? 'burst-chip-shed'
                              : 'burst-chip-err';
                        return (
                          <span
                            key={chip.slot}
                            role="listitem"
                            className={`burst-chip ${cls}`}
                            title={`#${chip.slot}: HTTP ${chip.status || 'ERR'} (${chip.latencyMs} ms)${
                              chip.retryAfter ? ` · Retry-After: ${chip.retryAfter}s` : ''
                            }`}
                          >
                            #{chip.slot} {chip.status || 'ERR'}
                            {chip.status === 429 ? ` ${chip.latencyMs}ms` : ''}
                          </span>
                        );
                      })}
                    </div>
                  </div>

                  {/* Part 2: Cancel */}
                  <div className="sub-evidence-card">
                    <div className="sub-evidence-head">
                      <span className="sub-evidence-title">Cancel</span>
                      <div className="sub-evidence-pills tabular">
                        <span className="sub-evidence-meta">
                          Aborted at {t6Result.abortedAtTokens}/{t6Result.targetMaxTokens}
                        </span>
                        <span
                          className={`badge ${
                            t6Result.cancelledDelta >= 1 ? 'badge-pass' : 'badge-fail'
                          }`}
                        >
                          cancelled: {t6Result.cancelledBefore} -&gt; {t6Result.cancelledAfter} (+
                          {t6Result.cancelledDelta})
                        </span>
                        <span className="sub-evidence-meta">{formatMs(t6Result.elapsedMs)}</span>
                      </div>
                    </div>

                    <div className="snippet-box">
                      <span className="snippet-text">{t6Result.capturedText || '—'}</span>
                      <span className="snippet-meta">
                        <span className="badge badge-warn">[aborted]</span>
                      </span>
                    </div>
                  </div>

                  {/* Part 3: 422 Guard */}
                  <div className="sub-evidence-card">
                    <div className="sub-evidence-head">
                      <span className="sub-evidence-title">422 Guard</span>
                      <div className="guard-pill-row tabular">
                        {t6Result.guardProbes.map((probe) => (
                          <span
                            key={probe.label}
                            className={`badge ${probe.status === 422 ? 'badge-pass' : 'badge-fail'}`}
                            title={probe.detail}
                          >
                            {probe.label}: {probe.status || 'ERR'}
                            <span className="guard-pill-ms">{formatMs(probe.latencyMs)}</span>
                          </span>
                        ))}
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  );
};
