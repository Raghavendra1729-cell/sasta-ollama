import { int, ms, one } from '../lib/format';
import { measuredFor, type MeasuredComparison } from '../lib/measured';
import type { LoadSummary } from '../lib/summarise';

interface RunsTableProps {
  runs: LoadSummary[];
  comparison: MeasuredComparison | null;
}

export function RunsTable({ runs, comparison }: RunsTableProps) {
  return (
    <div className="runs-scroll" tabIndex={0} role="region" aria-label="This browser's runs">
    <table className="runs">
      <thead>
        <tr>
          <th scope="col">Users</th>
          <th scope="col">Batching</th>
          <th scope="col">ok / 429 / errors</th>
          <th scope="col">First token p50</th>
          <th scope="col">Per-request tok/s</th>
          <th scope="col">Total tok/s</th>
        </tr>
      </thead>
      <tbody>
        {runs.map((r) => {
          const sameSettings = (r.batching === 'on' || r.batching === 'off') && comparison?.[r.batching].maxTokens === r.maxTokens;
          const measured = sameSettings ? measuredFor(comparison, r.users, r.batching as 'on' | 'off') : null;
          return (
            <tr key={r.finishedAt}>
              <td className="num">{int(r.users)}</td>
              <td>{r.batching}</td>
              <td className="num">
                {int(r.ok)} / {int(r.rejected429)} / {int(r.errors)}
              </td>
              <td className="num">{ms(r.ttftP50)}</td>
              <td className="num">{one(r.tpsP50)}</td>
              <td className="num">
                {one(r.totalTps)}
                {measured !== null && <span className="runs-measured"> measured {one(measured)}</span>}
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
    </div>
  );
}
