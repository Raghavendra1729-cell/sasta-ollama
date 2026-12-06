import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  ApiError,
  fetchHealth,
  fetchMetrics,
  streamChatCompletion,
} from './api';
import { Header } from './components/Header';
import { PlaygroundView } from './components/PlaygroundView';
import { TestSuiteView } from './components/TestSuiteView';
import {
  ApiChatMessage,
  CompletionStats,
  DecodeStep,
  FinishReason,
  HealthResponse,
  MetricsResponse,
  RunError,
  SamplingConfig,
  ViewId,
} from './types';

const INITIAL_CONFIG: SamplingConfig = {
  temperature: 0.7,
  top_k: 40,
  top_p: 0.9,
  max_tokens: 128,
  use_prefix_cache: true,
};

function readViewFromUrl(): ViewId {
  if (typeof window === 'undefined') return 'playground';
  const param = new URLSearchParams(window.location.search).get('view');
  if (param === 'tests') {
    return 'tests';
  }
  return 'playground';
}

function writeViewToUrl(view: ViewId): void {
  if (typeof window === 'undefined') return;
  const url = new URL(window.location.href);
  if (view === 'playground') {
    const current = url.searchParams.get('view');
    if (current === null || current === 'playground') return;
    url.searchParams.delete('view');
  } else {
    if (url.searchParams.get('view') === view) return;
    url.searchParams.set('view', view);
  }
  window.history.replaceState({ view }, '', `${url.pathname}${url.search}${url.hash}`);
}

export const App: React.FC = () => {
  const [activeView, setActiveView] = useState<ViewId>(() => readViewFromUrl());
  const [connected, setConnected] = useState(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);

  const [systemPrompt, setSystemPrompt] = useState('');
  const [prompt, setPrompt] = useState('');
  const [config, setConfig] = useState<SamplingConfig>(INITIAL_CONFIG);
  const [isGenerating, setIsGenerating] = useState(false);
  const [steps, setSteps] = useState<DecodeStep[]>([]);
  const [stats, setStats] = useState<CompletionStats | null>(null);
  const [finishReason, setFinishReason] = useState<FinishReason>(null);
  const [runError, setRunError] = useState<RunError | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  const handleSelectView = useCallback((view: ViewId) => {
    setActiveView(view);
    writeViewToUrl(view);
  }, []);

  useEffect(() => {
    writeViewToUrl(activeView);
  }, [activeView]);

  useEffect(() => {
    const onPopState = () => {
      setActiveView(readViewFromUrl());
    };
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  const refreshTelemetry = useCallback(async () => {
    try {
      const [metricsData, healthData] = await Promise.all([
        fetchMetrics(),
        fetchHealth().catch(() => null),
      ]);
      setMetrics(metricsData);
      if (healthData) setHealth(healthData);
      setConnected(true);
    } catch {
      try {
        const healthData = await fetchHealth();
        setHealth(healthData);
        setConnected(true);
      } catch {
        setConnected(false);
      }
    }
  }, []);

  useEffect(() => {
    void refreshTelemetry();
    const timer = window.setInterval(() => {
      void refreshTelemetry();
    }, 2500);
    return () => window.clearInterval(timer);
  }, [refreshTelemetry]);

  const handleStop = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  const handleClearRun = useCallback(() => {
    if (isGenerating) return;
    setSteps([]);
    setStats(null);
    setFinishReason(null);
    setRunError(null);
  }, [isGenerating]);

  const handleGenerate = useCallback(async () => {
    const trimmed = prompt.trim();
    if (!trimmed || isGenerating) return;

    const apiMessages: ApiChatMessage[] = [];
    if (systemPrompt.trim()) {
      apiMessages.push({ role: 'system', content: systemPrompt });
    }
    apiMessages.push({ role: 'user', content: trimmed });

    setSteps([]);
    setStats(null);
    setFinishReason(null);
    setRunError(null);
    setIsGenerating(true);

    const controller = new AbortController();
    abortRef.current = controller;
    let stepIndex = 0;

    try {
      await streamChatCompletion(
        apiMessages,
        config,
        {
          onToken: (text, topCandidates, itlMs) => {
            const nextStep: DecodeStep = {
              index: stepIndex,
              text,
              topCandidates,
              itlMs,
            };
            stepIndex += 1;
            setSteps((prev) => [...prev, nextStep]);
          },
          onFinal: (reason, finalStats) => {
            setFinishReason(reason ?? 'stop');
            if (finalStats) setStats(finalStats);
          },
          onStreamError: (errorMessage) => {
            setFinishReason('error');
            setRunError({
              title: 'Stream error',
              detail: errorMessage,
            });
          },
        },
        controller.signal
      );
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        setFinishReason('cancelled');
      } else if (err instanceof ApiError) {
        setFinishReason('error');
        const title =
          err.status === 429
            ? 'Queue full'
            : err.status === 422
              ? 'Validation error'
              : 'Request error';
        setRunError({
          code: err.status,
          title,
          detail: err.detail,
          retryAfter: err.retryAfter,
        });
      } else {
        setConnected(false);
        setFinishReason('error');
        setRunError({
          title: 'Backend unreachable',
          detail: 'Could not reach the Mac MLX engine on 127.0.0.1:8000.',
        });
      }
    } finally {
      abortRef.current = null;
      setIsGenerating(false);
      void refreshTelemetry();
    }
  }, [config, isGenerating, prompt, refreshTelemetry, systemPrompt]);

  return (
    <div className="app-shell">
      <a href="#main-content" className="skip-link">
        Skip to main content
      </a>

      <Header
        activeView={activeView}
        onSelectView={handleSelectView}
        connected={connected}
        health={health}
        modelName={metrics?.model ?? health?.model ?? null}
      />

      <main id="main-content" className="app-main" tabIndex={-1}>
        <div
          id="panel-playground"
          role="tabpanel"
          aria-labelledby="tab-playground"
          className="view-panel view-panel-fixed"
          hidden={activeView !== 'playground'}
        >
          <PlaygroundView
            connected={connected}
            systemPrompt={systemPrompt}
            onSystemPromptChange={setSystemPrompt}
            prompt={prompt}
            onPromptChange={setPrompt}
            config={config}
            onConfigChange={setConfig}
            isGenerating={isGenerating}
            steps={steps}
            stats={stats}
            finishReason={finishReason}
            error={runError}
            onGenerate={() => void handleGenerate()}
            onStop={handleStop}
            onClear={handleClearRun}
          />
        </div>

        <div
          id="panel-tests"
          role="tabpanel"
          aria-labelledby="tab-tests"
          className="view-panel view-panel-scroll"
          hidden={activeView !== 'tests'}
        >
          <TestSuiteView
            connected={connected}
            metrics={metrics}
            onRefreshTelemetry={refreshTelemetry}
          />
        </div>
      </main>
    </div>
  );
};

export default App;
