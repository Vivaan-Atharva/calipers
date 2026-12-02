# Difficulty dial

**Question it answers:** for this model, how hard does a strip have to be before it fails, and
can the factory produce verified tasks at exactly that difficulty?

## Axes (`axes.py`)

| Axis | Question | Knob, easy → hard | Probe (built, checked, never shipped) |
|---|---|---|---|
| `noise` | F2 PR interval | trace noise SD 0, 0.01, 0.02, 0.03, 0.045 mV | 0.06, 0.08 mV |
| `p_amp` | F2 PR interval | P-wave height 0.25, 0.18, 0.13, 0.09, 0.065 mV | 0.05, 0.04 mV |
| `avb_margin` | F5 PR > 200 ms rule | \|PR − 200\| = 90, 75, 62, 52, 44 ms | none (40 ms is the fairness floor) |

All other parameters stay fixed: difficulty-0 strips, style 0, no wander.

## Paired sweep (`sweep.py`)

1. Each strip (seed) is built at every level of the axis.
2. A strip is kept only if it passes V1–V3 at **every** level. So each level holds the same
   strips, and the only thing that differs between levels is the knob.
3. Each kept strip is then built at the probe levels. These are checked and counted in
   `funnel.json` → `dial.<axis>.probes`, but never shipped. Probes measure where verification
   stops.
4. In the first run, every probe failed. NeuroKit2 could no longer confirm the PR interval at
   0.06 mV of noise, and V2 could no longer see P waves below 0.065 mV.

## Fit (`fit.py`)

- **Model:** P(correct) = logistic(a + b·pos), with pos ∈ [0, 1] and 0 = easiest.
- **Data:** every graded run. Errors and truncations are excluded, as in the certificate.
- **Ridge:** a small constant penalty (0.05·(a² + b²)) keeps all-right and all-wrong fits finite.
- **Bootstrap:** a cluster bootstrap over strips, so a strip's runs at every level are resampled together.
- **Trend:**
  - "harder": the bootstrap 95 % interval of b is below 0.
  - "easier": the interval is above 0.
  - "no clear trend": the interval includes 0.
- **Target:** for a target accuracy t, pos* = (logit(t) − a) / b, mapped back to a knob value. The
  95 % interval comes from the bootstrap. The status says when t is not reachable inside the
  swept range; the dial never extrapolates.

## Target sets

`calipers dial target` builds n new strips (new seeds) at the fitted knob value, and each one
must pass V1–V3. Running eval on that set measures the achieved accuracy, which checks the
prediction directly.
