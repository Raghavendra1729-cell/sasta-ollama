import { memo, useCallback, useRef, useState } from 'react';
import { NotReady } from '../components/NotReady';
import { BoundsCheck } from '../components/checks/BoundsCheck';
import { LatencyCheck } from '../components/checks/LatencyCheck';
import { MultiTurnCheck } from '../components/checks/MultiTurnCheck';
import { PrefixCacheCheck } from '../components/checks/PrefixCacheCheck';
import { ResilienceCheck } from '../components/checks/ResilienceCheck';
import { SamplingCheck } from '../components/checks/SamplingCheck';
import type { Suite, CheckStatus } from '../hooks/useLiveCheck';
import type { ServerStatus } from '../hooks/useServerStats';

const ORDER = ['prefix', 'latency', 'sampling', 'multiturn', 'bounds', 'resilience'];

export const ChecksPage = memo(function ChecksPage({ status }: { status: ServerStatus }) {
  const ready = status === 'ready';
  const [statuses, setStatuses] = useState<Record<string, CheckStatus>>({});
  const [busy, setBusy] = useState(false);
  const [resetKey, setResetKey] = useState(0);
  const runners = useRef(new Map<string, () => Promise<void>>());
  const busyRef = useRef(false);

  const claim = useCallback(() => {
    if (busyRef.current) return false;
    busyRef.current = true;
    setBusy(true);
    return true;
  }, []);
  const release = useCallback(() => {
    busyRef.current = false;
    setBusy(false);
  }, []);
  const register = useCallback((id: string, run: () => Promise<void>) => {
    runners.current.set(id, run);
  }, []);
  const report = useCallback((id: string, status: CheckStatus) => {
    setStatuses((prev) => (prev[id] === status ? prev : { ...prev, [id]: status }));
  }, []);

  const suite: Suite = { ready, busy, resetKey, claim, release, register, report };

  const runAll = async () => {
    if (!claim()) return;
    try {
      for (const id of ORDER) await runners.current.get(id)?.();
    } finally {
      release();
    }
  };

  const count = (s: CheckStatus) => ORDER.filter((id) => (statuses[id] ?? 'idle') === s).length;

  return (
    <div className="page">
      <div className="suite-bar">
        <h2>Live checks against the running server</h2>
        <p className="num tally" aria-label="Check counts">
          {count('pass')} passed, {count('fail')} failed, {count('idle') + count('running')} not run yet
        </p>
        <div className="actions">
          <button type="button" className="btn btn-primary" onClick={() => void runAll()} disabled={!ready || busy}>
            {busy ? 'Running' : `Run all ${ORDER.length}`}
          </button>
          <button type="button" className="btn" onClick={() => { setStatuses({}); setResetKey((k) => k + 1); }} disabled={busy}>
            Reset
          </button>
        </div>
      </div>
      <NotReady status={status}>The model is not ready, so the checks cannot run.</NotReady>
      <div className="test-stack">
        <PrefixCacheCheck suite={suite} />
        <LatencyCheck suite={suite} />
        <SamplingCheck suite={suite} />
        <MultiTurnCheck suite={suite} />
        <BoundsCheck suite={suite} />
        <ResilienceCheck suite={suite} />
      </div>
    </div>
  );
});
