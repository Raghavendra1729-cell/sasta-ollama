import { useCallback, useEffect, useState } from 'react';
import { Banner, LoadingBanner } from './components/Banner';
import { SecretBanner } from './components/SecretBanner';
import { Header, type ViewId } from './components/Header';
import { pollMs, useServerStats } from './hooks/useServerStats';
import { LoadPage } from './pages/LoadPage';
import { PlaygroundPage } from './pages/PlaygroundPage';
import { ChecksPage } from './pages/ChecksPage';

const VIEWS: ViewId[] = ['playground', 'load', 'checks'];

function viewFromUrl(): ViewId {
  const param = new URLSearchParams(window.location.search).get('view');
  return VIEWS.find((v) => v === param) ?? 'playground';
}

export default function App() {
  const [view, setView] = useState<ViewId>(viewFromUrl);
  const server = useServerStats({ fast: view === 'load' });

  const select = useCallback((next: ViewId) => {
    setView(next);
    const url = new URL(window.location.href);
    if (next === 'playground') url.searchParams.delete('view');
    else url.searchParams.set('view', next);
    window.history.replaceState(null, '', url);
  }, []);

  useEffect(() => {
    const onPop = () => setView(viewFromUrl());
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, []);

  const { status, health, stats, snapshot, history, retry, authFailures } = server;

  return (
    <div className="shell">
      <a href="#main" className="skip">
        Skip to content
      </a>
      <Header
        view={view}
        onSelect={select}
        status={status}
        model={health?.model ?? null}
        tokensPerSec={stats?.total_tokens_per_sec ?? null}
        active={stats?.active ?? null}
        maxBatch={stats?.max_batch ?? null}
      />

      {status === 'unreachable' && (
        <Banner tone="bad" action={{ label: 'Retry', onClick: retry }}>
          Can't reach the server at 127.0.0.1:8000. Start it with make start.
        </Banner>
      )}
      {status === 'needs-secret' && <SecretBanner rejections={authFailures} onSaved={retry} />}
      {status === 'loading' && <LoadingBanner />}
      {status === 'error' && (
        <Banner tone="bad">
          The model failed to load{health?.error ? `: ${health.error}` : ''}. Check the server log, then restart the server.
        </Banner>
      )}

      <main id="main" className="main" tabIndex={-1}>
        <div id="panel-playground" role="tabpanel" aria-labelledby="tab-playground" hidden={view !== 'playground'}>
          <PlaygroundPage ready={status === 'ready'} />
        </div>
        <div id="panel-load" role="tabpanel" aria-labelledby="tab-load" hidden={view !== 'load'}>
          <LoadPage snapshot={snapshot} status={status} history={history} sampleMs={pollMs(view === 'load')} />
        </div>
        <div id="panel-checks" role="tabpanel" aria-labelledby="tab-checks" hidden={view !== 'checks'}>
          <ChecksPage ready={status === 'ready'} />
        </div>
      </main>
    </div>
  );
}
