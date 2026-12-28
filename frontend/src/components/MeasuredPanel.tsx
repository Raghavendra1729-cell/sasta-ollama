import { int, one } from '../lib/format';
import { comparisonSentence, formatTtft, slowedDownNote, type MeasuredComparison } from '../lib/measured';

const day = (date: string) => (/^\d{4}-\d{2}-\d{2}/.test(date) ? date.slice(0, 10) : date);

export function MeasuredPanel({ comparison: c }: { comparison: MeasuredComparison | null }) {
  if (!c) {
    return (
      <section className="measured" aria-labelledby="measured-title">
        <h2 id="measured-title" className="measured-title">Load test results</h2>
        <p className="measured-empty">
          No load test results yet. Run make loadtest with batching on and off, then rebuild the UI.
        </p>
      </section>
    );
  }

  const refName = c.reference ? 'mlx_lm.server' : null;
  const users = c.on.levels.map((l) => l.users).filter((u) => c.off.levels.some((o) => o.users === u));
  const at = (s: typeof c.on | null, u: number) => s?.levels.find((l) => l.users === u);
  const ttftAt = (s: typeof c.on | null, u: number) => {
    const level = at(s, u);
    return level ? formatTtft(level.ttftP50Ms) : '-';
  };
  const max = Math.max(
    0,
    ...users.flatMap((u) => [at(c.on, u), at(c.off, u), at(c.reference, u)].map((l) => l?.totalTokS ?? 0))
  );
  const used = [c.on, c.off, ...(c.reference ? [c.reference] : [])];
  const newest = used.reduce((a, b) => ((Date.parse(b.date) || 0) > (Date.parse(a.date) || 0) ? b : a)).date;
  const sentence = comparisonSentence(c);
  const note = slowedDownNote(c);
  const machine = c.on.machine;

  const bar = (kind: string, name: string, tokS: number | undefined) =>
    tokS === undefined ? null : (
      <li className="measured-bar-row" key={kind}>
        <span className="measured-bar-name">{name}</span>
        <span className="measured-track">
          <span className={`measured-bar measured-bar-${kind}`} style={{ width: max > 0 ? `${(tokS / max) * 100}%` : '0%' }} />
        </span>
        <span className="measured-value">{one(tokS)}</span>
      </li>
    );

  return (
    <section className="measured" aria-labelledby="measured-title">
      <h2 id="measured-title" className="measured-title">
        Load test results
        {machine && <span className="measured-machine">{machine}</span>}
      </h2>
      {sentence && <p className="measured-sentence">{sentence}</p>}

      <ul className="measured-legend" aria-label="Legend">
        <li><span className="measured-swatch measured-bar-on" />Batching on</li>
        <li><span className="measured-swatch measured-bar-off" />Batching off</li>
        {refName && <li><span className="measured-swatch measured-bar-ref" />{refName}</li>}
      </ul>

      <h3 className="measured-sub">Total tokens per second</h3>
      {users.map((u) => (
        <div className="measured-group" key={u} role="group" aria-label={`${u} ${u === 1 ? 'user' : 'users'}`}>
          <div className="measured-users">{u} {u === 1 ? 'user' : 'users'}</div>
          <ul className="measured-bars">
            {bar('on', 'Batching on', at(c.on, u)?.totalTokS)}
            {bar('off', 'Batching off', at(c.off, u)?.totalTokS)}
            {bar('ref', refName ?? '', at(c.reference, u)?.totalTokS)}
          </ul>
        </div>
      ))}

      {note && <p className="measured-foot">{note}</p>}

      <h3 className="measured-sub">First token time, median</h3>
      <table className="measured-ttft">
        <thead>
          <tr>
            <th scope="col">Users</th>
            <th scope="col">Batching on</th>
            <th scope="col">Batching off</th>
            {refName && <th scope="col">{refName}</th>}
          </tr>
        </thead>
        <tbody>
          {users.map((u) => (
            <tr key={u}>
              <th scope="row">{u}</th>
              <td>{ttftAt(c.on, u)}</td>
              <td>{ttftAt(c.off, u)}</td>
              {refName && <td>{ttftAt(c.reference, u)}</td>}
            </tr>
          ))}
        </tbody>
      </table>

      <p className="measured-foot">
        Measured {day(newest)}
        {c.on.maxTokens !== null && c.on.maxTokens === c.off.maxTokens && `, ${int(c.on.maxTokens)} max tokens per request`}.
      </p>
      <details className="measured-others">
        <summary>Result files</summary>
        <ul className="measured-files">
          {used.map((s) => (
            <li key={s.file}>
              <code>{s.file}</code>
            </li>
          ))}
          {c.others.map((s) => (
            <li key={s.file}>
              <code>{s.file}</code>
              <span className="measured-levels">
                {s.levels.map((l) => `${l.users} ${l.users === 1 ? 'user' : 'users'}: ${one(l.totalTokS)} tok/s`).join(', ')}
              </span>
            </li>
          ))}
        </ul>
      </details>
    </section>
  );
}
