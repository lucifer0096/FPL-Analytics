# Experiment log (append-only)

Pre-registered record of model variants and evaluation results for the FPL
xP model. Rules:

- Entries are **append-only**: never edit a past entry's hypothesis, protocol
  or result; corrections are added as new entries that reference them.
- A model-affecting variant is logged (hypothesis + evaluation protocol +
  ship/no-ship decision rule) **before** its result is looked at, so the
  holdout is never tuned on.
- A variant ships only on out-of-sample evidence under its stated protocol;
  "no improvement" is a valid, recorded outcome.
- Walk-forward, backtest (chronological validation) and live results are
  labelled separately and never conflated.

Machine-readable results for the #17 experiments live in
`data/model/xp_experiments.json`; this file is the human decision record.

## E0 — Single-stage LightGBM baseline (production)

- **Hypothesis:** a single-stage LightGBM regressor on rolling-form,
  availability, team-form, fixture-difficulty and new-player-baseline
  features predicts next-GW total_points better than the naive baseline.
- **Protocol:** chronological split — train on seasons before 2025-26,
  validate on 2025-26 (never trained on). Re-run as walk-forward GW1-16
  2026-27 under W1 below.
- **Result (backtest):** MAE 0.9597 overall / 1.9625 played-only vs naive
  1.052 (`models/metrics.json`); 29,757 validation rows.
- **Decision:** ship (production model).

## E1 — Lagged minutes-bucket feature (#17)

- **Hypothesis:** explicit recent-minutes buckets help the model discount
  likely non-starters.
- **Protocol:** same chronological split as E0.
- **Result:** MAE 0.9597 / 1.9625 played — identical to baseline.
- **Decision:** no-ship (no measurable gain).

## E2 — Market signals (#17)

- **Hypothesis:** price/ownership-style market features add signal.
- **Protocol:** same chronological split as E0.
- **Result:** MAE 0.9600 overall / 1.9608 played-only.
- **Decision:** no-ship (overall worse; played-only change within noise).

## E3 — Recency-weighted training (#17)

- **Hypothesis:** weighting recent seasons more heavily adapts to the
  current scoring environment faster.
- **Protocol:** same chronological split as E0.
- **Result:** MAE 0.9598 / 1.9613 played-only.
- **Decision:** no-ship (no measurable gain).

## E4 — Single-stage/two-stage seed ensemble (#17)

- **Hypothesis:** blending the separately trained play-classifier +
  points-given-played model with the single-stage model reduces MAE.
- **Protocol:** same chronological split as E0; blend weights
  α ∈ {0.0, 0.5, 1.0} on the single-stage model.
- **Result:** α=0.5 → MAE 0.9590 / 1.9594 played-only (best by hair);
  α=0.0 → 0.9596; α=1.0 → 0.9597.
- **Decision:** no-ship (differences are within noise; added complexity not
  justified on this evidence).

## Data-blocked (not evaluated)

- **xG/xA features** — only present from 2022-23 in the feature table;
  earlier seasons are NaN, so a full-history model cannot use them without
  imputation.
- **Set-piece taker flags** — no committed source provides them.
- **Team Elo features** — not derivable from the committed fixtures/rows.

## W1 — Walk-forward GW1-16, 2026-27 (#16, verified externally in #19)

- **Hypothesis:** the production model (E0), retrained per target GW on
  data known before that GW (expanding window), beats the rolling-5
  naive baseline on the current season so far.
- **Protocol:** walk-forward GW1-16 2026-27, leakage-checked per GW;
  pooled row-level MAE, n=10,636.
- **Result:** model 1.1685 vs naive 1.2347 (RMSE 2.1206 vs 2.3506).
  Independently reproduced row-for-row by Dev Garg's TrialGate framework
  from `data/exports/trialgate/trialgate_export.csv` (#19), including all
  16 per-GW figures.
- **Subgroup finding (TrialGate):** played (n=4,936) model 1.9756 vs naive
  2.2756 (model wins big); did-not-play (n=5,700) model 0.4702 vs naive
  0.3341 (model **loses**). Now tracked permanently by #25
  (`data/scorecard/error_decomposition_2026-27.json`).
- **Decision:** keep E0 in production; subgroup finding motivates E5.

## E5 — Two-stage model: P(appear) × E[points | played] (#20, pre-registered 31 Dec 2026)

- **Hypothesis:** estimating appearance probability (and/or expected-minutes
  buckets 0 / 1–59 / 60+) separately, then points conditional on playing,
  fixes the DNP subgroup loss: likely-DNP rows get near-zero xP instead of
  the single-stage model's ~0.47 MAE there, without giving up the played
  subgroup win.
- **Protocol (fixed before running):** identical expanding-window
  walk-forward GW1-16 2026-27 evaluation as W1 — same folds, same leakage
  checks, same naive baseline, same n. Compare pooled MAE and the
  participation split against W1's reproduced figures.
- **Decision rule (fixed before running):** ship the two-stage variant as
  the production candidate only if, on this walk-forward, pooled MAE beats
  E0's 1.1685 **and** played-subgroup MAE is no worse than E0's 1.9756 by
  more than 0.05. Otherwise record no-ship with the numbers, whatever they
  are. A two-stage TrialGate-format export will be generated either way for
  independent checking.
- **Result (appended 31 Dec 2026, after the #20 run):** pooled two-stage
  MAE **1.1665** vs single-stage 1.1685 (Δ −0.0020, n=10,636); RMSE 2.1231
  vs 2.1206 (slightly worse). Subgroups: played 1.9759 vs single 1.9756
  (Δ +0.0003, inside the +0.05 tolerance); did-not-play 0.4655 vs single
  0.4696 vs naive 0.3333 — the DNP gap the issue targets is essentially
  unclosed. Per-GW and calibration-by-decile tables in
  `data/scorecard/walkforward_two_stage_2026-27.json`; two-stage export in
  `data/exports/trialgate/trialgate_export_two_stage.csv`.
- **Decision:** **no-ship (keep single-stage in production).** The
  pre-registered pooled/played conditions were met only by a within-noise
  margin (−0.0020 pooled MAE, +0.0003 played, RMSE worse) and the target
  DNP subgroup still loses to naive by ~0.13, so adopting the two-stage as
  production on this evidence would be overclaiming. Revisit if GW18+
  live scoring (#22) accumulates stronger evidence either way. This entry
  is the record; the E5 header above is unchanged.
