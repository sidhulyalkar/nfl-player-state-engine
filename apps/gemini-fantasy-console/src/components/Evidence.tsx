import type { ReactNode } from 'react';

/** Evidence provenance for every public number (v0.18 visual language).
 * OBSERVED: directly from data. DERIVED: computed server-side from observed
 * inputs. NOT VALIDATED: computed but not yet backtested/qualified.
 * UNAVAILABLE: missing — rendered as a badge, never as zero. */
export type Evidence = 'OBSERVED' | 'DERIVED' | 'NOT VALIDATED' | 'UNAVAILABLE';

export function EvidenceBadge({ evidence }: { evidence: Evidence }) {
  const cls = evidence.toLowerCase().replace(' ', '-');
  return <span className={`evidence-badge ${cls}`}>{evidence}</span>;
}

export interface ChartShellProps {
  title: string;
  evidence: Evidence;
  /** Plain-language takeaway; the chart is never the only carrier of meaning. */
  summary: string;
  /** Machine-readable payload for agents; rendered verbatim in details. */
  payload: Record<string, unknown>;
  /** Rows for the data table alternative. */
  table: { label: string; value: string }[];
  /** model / version / as-of / n */
  provenance: string;
  children: ReactNode;
}

export function ChartShell({ title, evidence, summary, payload, table, provenance, children }: ChartShellProps) {
  return (
    <div className="chart-shell">
      <div className="chart-shell-head"><strong>{title}</strong><EvidenceBadge evidence={evidence} /></div>
      {children}
      <p className="chart-shell-summary">{summary}</p>
      <details>
        <summary>Data table &amp; JSON</summary>
        <table><tbody>
          {table.map((row) => <tr key={row.label}><th>{row.label}</th><td>{row.value}</td></tr>)}
        </tbody></table>
        <pre>{JSON.stringify(payload, null, 2)}</pre>
      </details>
      <span className="chart-shell-provenance">{provenance}</span>
    </div>
  );
}

const finite = (v: number | null | undefined): v is number => v != null && Number.isFinite(v);

/** Q10/Q50/Q90 distribution strip, scaled to the values themselves.
 * Any missing quantile renders UNAVAILABLE — never a zero-width band at 0. */
export function DistributionStrip({ q10, q50, q90, unit = 'pts' }: {
  q10?: number | null; q50?: number | null; q90?: number | null; unit?: string;
}) {
  if (!finite(q10) || !finite(q50) || !finite(q90)) {
    return <div className="distribution-strip"><EvidenceBadge evidence="UNAVAILABLE" />
      <span className="chart-shell-summary">Distribution unavailable — quantiles not emitted for this player.</span></div>;
  }
  const lo = Math.min(0, q10);
  const hi = Math.max(q90, q50, 1);
  const pct = (v: number) => Math.max(0, Math.min(100, ((v - lo) / (hi - lo)) * 100));
  return (
    <div className="distribution-strip" role="img"
      aria-label={`Projection interval: q10 ${q10.toFixed(1)}, median ${q50.toFixed(1)}, q90 ${q90.toFixed(1)} ${unit}`}>
      <div className="distribution-track">
        <div className="distribution-band" style={{ left: `${pct(q10)}%`, width: `${Math.max(1.5, pct(q90) - pct(q10))}%` }} />
        <div className="distribution-median" style={{ left: `${pct(q50)}%` }} />
      </div>
      <div className="distribution-scale">
        <span>q10 {q10.toFixed(1)}</span><span>median {q50.toFixed(1)}</span><span>q90 {q90.toFixed(1)} {unit}</span>
      </div>
    </div>
  );
}

/** VORP/scarcity waterfall from server-computed values only (DERIVED).
 * Display scaling only — no model math in the browser. Missing rows are
 * shown as UNAVAILABLE, never zero. */
export function VorpWaterfall({ rows }: { rows: { label: string; value: number | null | undefined }[] }) {
  const values = rows.map((r) => r.value).filter(finite);
  const maxAbs = Math.max(1, ...values.map((v) => Math.abs(v)));
  return (
    <div className="vorp-waterfall">
      {rows.map((row) => (
        <div className="vorp-row" key={row.label}>
          <span>{row.label}</span>
          {finite(row.value) ? (
            <div className="vorp-bar-track">
              <div className="vorp-zero" style={{ left: '50%' }} />
              <div className={`vorp-bar ${row.value >= 0 ? 'positive' : 'negative'}`}
                style={row.value >= 0
                  ? { left: '50%', width: `${(row.value / maxAbs) * 50}%` }
                  : { right: '50%', width: `${(-row.value / maxAbs) * 50}%` }} />
            </div>
          ) : <EvidenceBadge evidence="UNAVAILABLE" />}
          <span>{finite(row.value) ? `${row.value > 0 ? '+' : ''}${row.value.toFixed(1)}` : '—'}</span>
        </div>
      ))}
    </div>
  );
}
