import { useEffect, useMemo, useState } from 'react';
import { AlertTriangle, CheckCircle2, Database, Gauge, ShieldCheck, TrendingUp } from 'lucide-react';
import {
  Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer,
  Tooltip, XAxis, YAxis,
} from 'recharts';
import type { MethodComparisonRow, ModelObservatoryResponse } from '../../shared/types';
import { api } from '../lib/api';
import { EvidenceBadge, type Evidence } from './Evidence';
import { EvidenceFactoryPanel } from './EvidenceFactoryPanel';
import { LiveShadowSeasonPanel } from './LiveShadowSeasonPanel';
import { ModeBadge } from './ModeBadge';
import { ShadowEvaluationPanel } from './ShadowEvaluationPanel';
import { StructuredIntelligencePanel } from './StructuredIntelligencePanel';
import './observatory-reliability.css';

function metric(value: number | null | undefined, digits = 3) {
  return value == null || !Number.isFinite(value) ? '—' : value.toFixed(digits);
}

function percent(value: number | null | undefined, digits = 1) {
  return value == null || !Number.isFinite(value) ? '—' : `${(value * 100).toFixed(digits)}%`;
}

/** Missing values stay null so charts gap instead of drawing a zero bar. */
function scaledPercent(value: number | null | undefined) {
  return value == null || !Number.isFinite(value) ? null : value * 100;
}

function badge(value: string | undefined, fallback: Evidence): Evidence {
  return value === 'OBSERVED' || value === 'DERIVED' || value === 'NOT VALIDATED' || value === 'UNAVAILABLE'
    ? value
    : fallback;
}

/** Champion-vs-challenger forest: paired pinball effect per challenger/scope.
 * Positive (right of zero) = champion had lower pinball loss on identical
 * player-weeks. Whiskers are the descriptive interval from the API. */
function ComparisonForest({ rows }: { rows: MethodComparisonRow[] }) {
  const extent = Math.max(
    0.01,
    ...rows.flatMap((row) => [Math.abs(row.ci95_low), Math.abs(row.ci95_high)]),
  );
  const pct = (value: number) => 50 + (value / extent) * 48;
  return <div className="forest-plot" role="img"
    aria-label="Forest plot of paired pinball effect, challenger minus champion, by challenger and position">
    {rows.map((row) => {
      const label = row.scope === 'overall'
        ? `${row.challenger.replaceAll('_', ' ')} · overall`
        : `${row.challenger.replaceAll('_', ' ')} · ${row.position ?? ''}`;
      return <div className={`forest-row${row.scope === 'overall' ? ' overall' : ''}`}
        key={`${row.challenger}-${row.scope}-${row.position ?? ''}`}>
        <span className="forest-label">{label}</span>
        <span className="forest-track">
          <span className="forest-zero" />
          <span className="forest-ci" style={{
            left: `${pct(row.ci95_low)}%`,
            width: `${Math.max(0.5, pct(row.ci95_high) - pct(row.ci95_low))}%`,
          }} />
          <span className="forest-point" style={{ left: `${pct(row.pinball_effect_challenger_minus_champion)}%` }} />
        </span>
        <span className="forest-value">
          {row.pinball_effect_challenger_minus_champion >= 0 ? '+' : ''}
          {row.pinball_effect_challenger_minus_champion.toFixed(3)}
          <small> n={row.paired_rows.toLocaleString()}</small>
        </span>
      </div>;
    })}
    <div className="forest-axis"><span>challenger better</span><span>0</span><span>champion better</span></div>
  </div>;
}

const ACCURACY_FACETS = [
  { key: 'mae', label: 'q50 MAE', unit: 'pts' },
  { key: 'pinball', label: 'Mean pinball', unit: 'pts' },
  { key: 'width', label: '80% interval width', unit: 'pts' },
] as const;

export function ModelDiagnosticsPanel() {
  const [payload, setPayload] = useState<ModelObservatoryResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    api.modelObservatory().then((result) => {
      if (!active) return;
      setPayload(result);
      setError(null);
    }).catch((reason) => {
      if (!active) return;
      setError(reason instanceof Error ? reason.message : 'Model observatory unavailable.');
    });
    return () => { active = false; };
  }, []);

  const positions = useMemo(() => (payload?.diagnostics.by_position ?? []).map((row) => ({
    position: row.position,
    coverage: scaledPercent(row.empirical_80_coverage),
    coverageQ10: scaledPercent(row.coverage_q10),
    coverageQ50: scaledPercent(row.coverage_q50),
    coverageQ90: scaledPercent(row.coverage_q90),
    mae: row.q50_mae ?? null,
    pinball: row.mean_pinball ?? null,
    width: row.mean_interval_width ?? null,
    rows: row.rows,
  })), [payload]);

  const seasons = useMemo(() => (payload?.diagnostics.by_season ?? []).map((row) => ({
    season: row.season,
    coverage: scaledPercent(row.empirical_80_coverage),
    mae: row.q50_mae ?? null,
    width: row.mean_interval_width ?? null,
    rows: row.rows,
  })), [payload]);

  const diagnostics = payload?.diagnostics;
  const overall = diagnostics?.overall;
  const health = payload?.artifact_health;
  const authority = payload?.authority;
  const graphHealth = payload?.player_state_graph?.health;
  const unavailable = Boolean(error) || diagnostics?.data_mode === 'UNAVAILABLE';
  const evidence = diagnostics?.evidence;
  const diagnosticsBadge = unavailable ? 'UNAVAILABLE' : badge(evidence?.badge, 'DERIVED');
  const comparison = diagnostics?.method_comparison ?? [];
  const window = evidence?.window;
  const provenance = diagnostics && !unavailable
    ? [
        `${diagnostics.method.replaceAll('_', ' ')} · ${diagnostics.target.replaceAll('_', ' ')}`,
        window?.season_min != null ? `seasons ${window.season_min}–${window.season_max}` : null,
        evidence?.rows_evaluated != null ? `n=${evidence.rows_evaluated.toLocaleString()} player-weeks` : null,
        diagnostics.artifact?.path ?? null,
      ].filter(Boolean).join(' · ')
    : null;

  return <div className="model-observatory-block">
    <section className="panel model-observatory-hero wide">
      <div><div className="badge-line"><span className="eyebrow">Model observatory</span><ModeBadge mode="historical"/></div><h2>Calibration before confidence</h2><p>Frozen out-of-sample diagnostics stay visually separate from live projections. The research graph can earn promotion here, but this screen cannot grant it by appearance alone.</p></div>
      <div className="authority-chip"><ShieldCheck size={18}/><div><span>Production champion</span><strong>{authority?.production_champion?.replaceAll('_', ' ') ?? 'Loading'}</strong><small>Player State Graph · {authority?.player_state_graph?.replaceAll('_', ' ') ?? 'research challenger'}</small></div></div>
    </section>

    {(error || diagnostics?.error) && <section className="panel observatory-error wide"><AlertTriangle size={18}/><div><strong>Model observatory unavailable.</strong><span>{error ?? diagnostics?.error}</span></div><EvidenceBadge evidence="UNAVAILABLE"/></section>}

    <div className="metric-grid wide observatory-metrics">
      <section className="metric-card"><div className="metric-icon"><Gauge size={20}/></div><span>Empirical 80% coverage</span><strong>{unavailable ? '—' : percent(overall?.empirical_80_coverage)}</strong><small>{unavailable ? 'frozen artifact not readable' : overall?.calibration_status?.replaceAll('_', ' ').toLowerCase() ?? 'diagnostic loading'}</small><EvidenceBadge evidence={diagnosticsBadge}/></section>
      <section className="metric-card"><div className="metric-icon"><TrendingUp size={20}/></div><span>q50 MAE</span><strong>{unavailable ? '—' : metric(overall?.q50_mae, 2)}</strong><small>held-out median error, pts</small><EvidenceBadge evidence={diagnosticsBadge}/></section>
      <section className="metric-card"><div className="metric-icon"><Database size={20}/></div><span>Mean pinball</span><strong>{unavailable ? '—' : metric(overall?.mean_pinball)}</strong><small>q10 / q50 / q90 average, pts</small><EvidenceBadge evidence={diagnosticsBadge}/></section>
      <section className="metric-card"><div className="metric-icon"><CheckCircle2 size={20}/></div><span>Research artifacts</span><strong>{health ? `${health.available}/${health.total}` : '—'}</strong><small>{graphHealth?.available ? 'state graph mounted' : health?.missing?.length ? `${health.missing.length} missing` : 'core research mounted'}</small><EvidenceBadge evidence={health ? 'OBSERVED' : 'UNAVAILABLE'}/></section>
    </div>
    {provenance && <p className="observatory-provenance wide">{provenance}. {evidence?.basis}</p>}

    <EvidenceFactoryPanel/>
    <LiveShadowSeasonPanel/>
    <StructuredIntelligencePanel/>
    <ShadowEvaluationPanel evaluation={payload?.player_state_graph?.shadow_evaluation}/>

    <div className="observatory-chart-grid wide">
      <section className="panel chart-panel">
        <div className="panel-heading"><div><span className="eyebrow">Position calibration</span><h2>Does the 80% interval actually cover 80%?</h2></div><EvidenceBadge evidence={positions.length ? diagnosticsBadge : 'UNAVAILABLE'}/></div>
        {positions.length ? <ResponsiveContainer width="100%" height={300}><BarChart data={positions}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="position"/><YAxis domain={[0, 100]} unit="%"/><Tooltip formatter={(value) => typeof value === 'number' ? `${value.toFixed(1)}%` : value}/><ReferenceLine y={80} strokeDasharray="6 4" label="80% target"/><Bar dataKey="coverage" name="Empirical coverage"/></BarChart></ResponsiveContainer> : <div className="empty-state"><AlertTriangle size={18}/><span>{unavailable ? 'Position diagnostics unavailable — frozen artifact not readable.' : 'Position diagnostics need enough frozen rows to clear the minimum sample gate.'}</span></div>}
      </section>
      <section className="panel chart-panel">
        <div className="panel-heading"><div><span className="eyebrow">Coverage by quantile</span><h2>Share of outcomes at or below each quantile</h2></div><EvidenceBadge evidence={positions.length ? diagnosticsBadge : 'UNAVAILABLE'}/></div>
        {positions.length ? <><ResponsiveContainer width="100%" height={300}><BarChart data={positions}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="position"/><YAxis domain={[0, 100]} unit="%"/><Tooltip formatter={(value) => typeof value === 'number' ? `${value.toFixed(1)}%` : value}/><Legend/><ReferenceLine y={10} strokeDasharray="6 4" label="q10 nominal"/><ReferenceLine y={50} strokeDasharray="6 4" label="q50 nominal"/><ReferenceLine y={90} strokeDasharray="6 4" label="q90 nominal"/><Bar dataKey="coverageQ10" name="≤ q10 (nominal 10%)"/><Bar dataKey="coverageQ50" name="≤ q50 (nominal 50%)"/><Bar dataKey="coverageQ90" name="≤ q90 (nominal 90%)"/></BarChart></ResponsiveContainer><p className="chart-shell-summary">A calibrated q10 sits above only 10% of outcomes. Bars far from their dashed nominal line are miscalibration, even when the 80% interval looks on target.</p></> : <div className="empty-state"><AlertTriangle size={18}/><span>Quantile coverage unavailable for the mounted artifact.</span></div>}
      </section>
    </div>

    <section className="panel chart-panel wide">
      <div className="panel-heading"><div><span className="eyebrow">Error and sharpness</span><h2>Accuracy by position, one scale per metric</h2></div><EvidenceBadge evidence={positions.length ? diagnosticsBadge : 'UNAVAILABLE'}/></div>
      {positions.length ? <div className="accuracy-facets">{ACCURACY_FACETS.map((facet) => (
        <div className="accuracy-facet" key={facet.key}>
          <h3>{facet.label} <small>({facet.unit})</small></h3>
          <ResponsiveContainer width="100%" height={220}><BarChart data={positions}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="position"/><YAxis domain={[0, 'auto']} unit={` ${facet.unit}`}/><Tooltip formatter={(value) => typeof value === 'number' ? `${value.toFixed(2)} ${facet.unit}` : value}/><Bar dataKey={facet.key} name={facet.label}/></BarChart></ResponsiveContainer>
        </div>
      ))}</div> : <div className="empty-state"><AlertTriangle size={18}/><span>No position-level diagnostic rows were returned.</span></div>}
      <p className="chart-shell-summary">MAE, pinball, and interval width share point units but not scale or meaning, so each gets its own axis instead of one mixed-unit chart.</p>
    </section>

    <section className="panel chart-panel wide">
      <div className="panel-heading"><div><span className="eyebrow">Champion vs challenger</span><h2>Paired pinball effect on identical player-weeks</h2></div><span className="badge-line"><EvidenceBadge evidence={comparison.length ? badge(evidence?.comparison_badge, 'DERIVED') : 'UNAVAILABLE'}/><EvidenceBadge evidence={comparison.length ? badge(evidence?.comparison_ci_badge, 'NOT VALIDATED') : 'UNAVAILABLE'}/></span></div>
      {comparison.length ? <><ComparisonForest rows={comparison}/><p className="chart-shell-summary">Effect is challenger minus champion mean pinball (pts); right of zero means the champion ({diagnostics?.method.replaceAll('_', ' ')}) had lower quantile loss on the same frozen rows. {evidence?.comparison_ci_note}</p></> : <div className="empty-state"><AlertTriangle size={18}/><span>No challenger method rows pair with the champion in the frozen artifact, so no effect is shown rather than a zero.</span></div>}
    </section>

    <section className="panel chart-panel wide">
      <div className="panel-heading"><div><span className="eyebrow">Season drift</span><h2>Calibration and median error over time</h2></div><small>Coverage target remains 80% across seasons.</small><EvidenceBadge evidence={seasons.length ? diagnosticsBadge : 'UNAVAILABLE'}/></div>
      {seasons.length ? <ResponsiveContainer width="100%" height={320}><LineChart data={seasons}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="season"/><YAxis yAxisId="coverage" domain={[0, 100]} unit="%"/><YAxis yAxisId="error" orientation="right" unit=" pts"/><Tooltip/><Legend/><ReferenceLine yAxisId="coverage" y={80} strokeDasharray="6 4"/><Line yAxisId="coverage" type="monotone" dataKey="coverage" name="80% coverage" strokeWidth={2}/><Line yAxisId="error" type="monotone" dataKey="mae" name="q50 MAE" strokeWidth={2}/></LineChart></ResponsiveContainer> : <div className="empty-state"><AlertTriangle size={18}/><span>Season-level drift diagnostics are unavailable for the mounted artifact.</span></div>}
    </section>

    <section className="panel observatory-contract wide">
      <div><ShieldCheck size={20}/><div><span className="eyebrow">Interpretation contract</span><h2>What these charts mean</h2></div></div>
      <div className="contract-grid"><article><strong>Coverage</strong><span>Observed share of outcomes between q10 and q90. The nominal target is 80%.</span></article><article><strong>Sharpness</strong><span>Narrower intervals are useful only when coverage remains calibrated. Width alone is not a win.</span></article><article><strong>Pinball</strong><span>Quantile loss rewards accurate distributional forecasts and penalizes misses asymmetrically.</span></article><article><strong>Authority</strong><span>Historical diagnostics inform promotion gates. They do not silently replace the live production champion.</span></article></div>
    </section>
  </div>;
}
