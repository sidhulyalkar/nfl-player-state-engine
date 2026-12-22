interface Props { floor?: number | null; median?: number | null; ceiling?: number | null; max?: number }

const finite = (v: number | null | undefined): v is number => v != null && Number.isFinite(v);

/** Mini q10/q50/q90 range. Missing quantiles render UNAVAILABLE, never zero. */
export function SparkRange({ floor, median, ceiling, max = 35 }: Props) {
  if (!finite(floor) || !finite(median) || !finite(ceiling)) {
    return <span className="evidence-badge unavailable" title="Quantiles not emitted">UNAVAILABLE</span>;
  }
  const pct = (v: number) => Math.max(0, Math.min(100, (v / max) * 100));
  const left = pct(floor); const middle = pct(median); const right = pct(ceiling);
  return (
    <div className="spark-range" role="img" aria-label={`Projection interval q10 ${floor.toFixed(1)}, median ${median.toFixed(1)}, q90 ${ceiling.toFixed(1)}`}>
      <div className="spark-track" />
      <div className="spark-band" style={{ left: `${left}%`, width: `${Math.max(2, right - left)}%` }} />
      <div className="spark-dot" style={{ left: `${middle}%` }} />
    </div>
  );
}
