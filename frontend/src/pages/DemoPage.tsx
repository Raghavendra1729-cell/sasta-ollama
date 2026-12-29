import { RecordedAnswer } from '../components/RecordedAnswer';
import { RunComparison } from '../components/RunComparison';
import { one } from '../lib/format';
import { prefersReducedMotion } from '../lib/motion';
import { loadSentence, machineName, recordedDay, runNumbers, type Recording } from '../lib/recording';
import type { Recordings } from '../lib/recordings';

const CODE = 'https://github.com/Raghavendra1729-cell/sasta-ollama';

const served = (rec: Recording) => runNumbers(rec).servedMs;
const seconds = (ms: number) => `${one(ms / 1000)}\u00a0s`;

// The UI without a server: everything on this page comes from files that were recorded before.
export function DemoPage({ runs, answer }: Recordings) {
  return (
    <div className="shell">
      <a href="#main" className="skip">
        Skip to content
      </a>
      <header className="header">
        <div className="header-row">
          <div className="brand">
            <span className="brand-name" translate="no">
              Sasta Ollama
            </span>
            <span className="muted">Recorded demo</span>
          </div>
          <a className="header-link" href={CODE}>
            Code on GitHub
          </a>
        </div>
      </header>

      <main id="main" className="main" tabIndex={-1}>
        {runs && answer ? (
          <Demo runs={runs} answer={answer} />
        ) : (
          <p className="empty">
            This build has no recordings. <code>make record-demo</code> makes them.
          </p>
        )}
      </main>
    </div>
  );
}

function Demo({ runs, answer }: { [K in keyof Recordings]: NonNullable<Recordings[K]> }) {
  const calm = prefersReducedMotion();
  const { on, off } = runs;

  return (
    <div className="page demo">
      <div className="demo-intro">
        <h1>A small LLM server that answers {on.load.users} people at once on my Mac</h1>
        <p className="lead">
          With batching, one step of the GPU writes the next token of every answer. That way, {on.load.users} users were all served after{' '}
          {seconds(served(on))}. One at a time, the same users took {seconds(served(off))}, {one(served(off) / served(on))} times as long.
        </p>
        <p className="recorded-label">
          Recorded on {recordedDay(on)} on a {machineName(on.machine)}. No model is running here.
        </p>
      </div>

      <section aria-labelledby="runs-title">
        <div className="section-head">
          <h2 id="runs-title">The same users on the same clock</h2>
          <p className="hint">
            {loadSentence(on.load)} Every bar is one answer. This is one recorded run, the <a href={`${CODE}#what-i-measured`}>benchmark in the README</a> has three for each
            number of users.
          </p>
          {calm && <p className="hint">Your system asks for less motion, so both runs are shown finished. Move the slider to walk through them.</p>}
        </div>
        <RunComparison on={on} off={off} autoplay={!calm} />
      </section>

      <section aria-labelledby="answer-title">
        <div className="section-head">
          <h2 id="answer-title">What the model weighed for every word</h2>
          <p className="hint">
            One recorded answer, shown as in my UI. Click a word to see the five tokens that were most likely at that step. Dotted words had less than
            50%.
          </p>
        </div>
        <RecordedAnswer answer={answer} />
      </section>
    </div>
  );
}
