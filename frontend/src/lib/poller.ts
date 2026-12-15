export interface Poller {
  restart: () => void;
  stop: () => void;
}

// Runs one tick at a time, then waits interval() ms (read after each tick). restart() aborts the chain in flight and starts a new one, so two chains never run together.
export function createPoller(tick: (signal: AbortSignal) => Promise<void>, interval: () => number): Poller {
  let controller: AbortController | null = null;
  let timer: ReturnType<typeof setTimeout> | undefined;

  const stop = () => {
    controller?.abort();
    controller = null;
    clearTimeout(timer);
  };

  const restart = () => {
    stop();
    const mine = new AbortController();
    controller = mine;
    const run = async () => {
      try {
        await tick(mine.signal);
      } catch {
        // the tick reports its own errors; a throw must not end the chain
      }
      if (!mine.signal.aborted) timer = setTimeout(run, interval());
    };
    void run();
  };

  return { restart, stop };
}
