import { buildRows, fmtEv, fmtOdds, fmtPct, fmtTime, leagueName } from "@/lib/format";
import type { Fixture } from "@/lib/types";

function StatusBadge({ f }: { f: Fixture }) {
  if (f.status === "live") return <span className="badge live">LIVE</span>;
  if (f.status === "finished") {
    return <span className="badge">FT {f.home_goals ?? "-"}–{f.away_goals ?? "-"}</span>;
  }
  return <span className="badge">{fmtTime(f.kickoff_at)}</span>;
}

export default function FixtureCard({ f }: { f: Fixture }) {
  const { rows, margin } = buildRows(f);
  const hasModel = f.outcomes.length > 0;
  const hasOdds = rows.some((r) => r.odds !== null);
  const bookmaker = f.odds?.bookmaker ?? null;

  return (
    <article className={`card${f.outcomes.some((o) => o.is_value) ? " has-value" : ""}`}>
      <div className="card-head">
        <span className="muted small">{leagueName(f.league)}</span>
        <StatusBadge f={f} />
      </div>
      <h3>
        {f.home_team} <span className="muted">vs</span> {f.away_team}
      </h3>

      {hasOdds ? (
        <table>
          <thead>
            <tr>
              <th>Outcome</th>
              <th title="Model probability">Model</th>
              <th>Odds</th>
              <th title="Bookmaker probability with the margin removed">Implied</th>
              <th title="Expected value = model probability × odds − 1">EV</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.key} className={r.isValue ? "value-row" : undefined}>
                <td>{r.label}</td>
                <td>{r.model !== null ? fmtPct(r.model) : "–"}</td>
                <td>{r.odds !== null ? fmtOdds(r.odds) : "–"}</td>
                <td>{r.implied !== null ? fmtPct(r.implied) : "–"}</td>
                <td>
                  {r.ev !== null ? fmtEv(r.ev) : "–"}
                  {r.isValue && <span className="tag">value</span>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : (
        <p className="muted small">Odds not available yet.</p>
      )}

      {hasOdds && !hasModel && <p className="muted small">Model probabilities not available for this match yet.</p>}

      {f.analysis && (
        <p className="analysis">
          <strong>Analysis</strong> {f.analysis}
        </p>
      )}

      <p className="muted small foot">
        {bookmaker ? `Odds: ${bookmaker}` : "Odds: n/a"}
        {margin !== null ? ` · margin ${(margin * 100).toFixed(1)}%` : ""}
        {f.evaluated_at ? ` · model run ${fmtTime(f.evaluated_at)}` : ""}
      </p>
    </article>
  );
}
