# VISUALS.md — chart catalogue (v0.18)

Visual language: Okabe-Ito colourblind-safe palette (`src/tokens.css` is the
single source), blue vs vermillion for opposing meaning (never green/red),
uncertainty as lightness/width. Every chart ships with a JSON payload, a data
table, a plain-language summary, provenance (model/version/as-of/n), and an
evidence badge. Missing data renders **UNAVAILABLE**, never zero.

## Evidence badges
- **OBSERVED** — directly from data.
- **DERIVED** — computed server-side from observed inputs (browser displays only; no model math in TypeScript).
- **NOT VALIDATED** — computed but not yet backtested/qualified.
- **UNAVAILABLE** — not emitted / missing. Dashed badge, never a zero value.

## Components (`apps/gemini-fantasy-console/src/components/Evidence.tsx`)
| Component | Shows | Evidence | Notes |
| --- | --- | --- | --- |
| `EvidenceBadge` | provenance label | — | four states above |
| `ChartShell` | title + badge + summary + table/JSON details + provenance | per chart | chart is never the only carrier of meaning |
| `DistributionStrip` | Q10/Q50/Q90 scaled to values | DERIVED | replaces the old hardcoded 10%/80% fan track; missing quantile → UNAVAILABLE |
| `VorpWaterfall` | VORP / floor / upside vs replacement, zero-centred | DERIVED | server values only; no SHAP (not emitted) |
| `SparkRange` | mini q10/q50/q90 in tables | DERIVED | null-safe; UNAVAILABLE badge instead of 0-default band |

## Streamlined metrics surfaced
Only metrics computed in-repo, provenance-badged: q10/q50/q90 quantiles,
interval width + relative width, replacement margins (q10/q50/q90), VORP /
floor / upside VORP per decision, availability + opportunity confidence
(model inputs, labelled as such). Benchmark context: quantile engine
benchmarked 2021–2025 out-of-sample by pinball loss (see MODEL_CARD.md).
No SHAP/attribution is shown because none is emitted.

## Not yet (gated)
RedZone win-probability/EPA visuals wait for a real live pipeline +
backtests (Brier/log-loss vs naive/spread) before any intelligence claim.
Play Lab surfaces merge only after #108 qualification + CI on exact heads.
