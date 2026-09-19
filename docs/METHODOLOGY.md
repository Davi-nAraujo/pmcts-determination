# Methodology — what decides what, and on which data

This is the protocol the manuscript describes and the code enforces. It is
fixed before any result is produced; the repository's history records when.

## The rule

Two jobs, and no data does both:

- **Selection** — choosing a configuration.
- **Estimation** — the number that gets published.

The corpus is 140 subjects: a **117-subject development pool** (train 104 +
val 13) and **23 held-out test subjects**. Every decision is made inside the
pool, by 5-fold subject-level cross-validation. The test partition is read once,
in stage 7, after every model is fixed.

Because a genuine held-out set exists and is read once, nested cross-validation
is not required: nested CV is the remedy when the cross-validation *is* the
reported estimate; here it is the selection instrument and the test set is the
estimate.

## Declared before any run

**The architecture carried into stages 3–7 is YOLO26n.** It is chosen a priori
for deployment efficiency — about 1.5 M parameters, against about 24 M for
ResNet50 and about 86 M for ViT-B/16 — for a tool meant to run on forensic
workstations. Stage 2 therefore does not select an architecture: Table 2 is a
benchmark of all seven, ranked by out-of-fold case-level macro-F1 with 95%
intervals, paired tests against YOLO26n and parameter counts. No ranking rule is shaped around this choice. If
YOLO26n ranks first, the paper says both that it ranks first and that it was
pre-specified; if it does not, the paper says it was pre-specified and reports
where it ranks. (YOLO11n has the same parameter count, so no efficiency argument
separates those two.)

**The delivered model is the seed-42 run of stage 7.** The final model is
trained under five seeds — 42, 43, 44, 45 and 46 — and the other four give the
seed-to-seed distribution reported beside it.

**Configurations are compared on out-of-fold case-level macro-F1** — the
Equation 1 case predictions pooled over all 117 pool subjects — because the
classes are imbalanced (~25% female) and accuracy rewards favouring the majority.

## Stage → decision → data

| Stage | What it produces | Data | Unit of work |
|---|---|---|---|
| 1 | The PNG corpus (reference code; see its README) | DICOM archive | — |
| 2 | Architecture benchmark, Table 2 — **no selection** | 5-fold CV over the pool | one per architecture (7) |
| 3 | Size × augmentation × task, Table 3 and Fig. 4 | Same CV | one per cell (18) |
| 4 | TOPSIS/VIKOR ranking, Tables 4–5 | Out-of-fold metrics of stage 3 | CPU, minutes |
| 5 | Hyperparameters, Table 6 | Same CV, genetic search | one (sequential) |
| 6 | Reported cross-validation, Table 7; weighting ablation | Same CV | two: with / without Eq. 2 |
| 7 | Final model; performance estimate, Table 8 and Fig. 5 | Train on the pool; **test read once** | one per seed (5) |
| 8 | Grad-CAM figures, Figs. 6–9 | The delivered model | — |

Folds are built by `StratifiedKFold(5, shuffle=True, random_state=42)` over
**subjects**, stratified by sex. A subject's 22 projections are not 22
independent samples; splitting them across a fold boundary would leak.
Stratifying on sex keeps the female proportion equal in every fold, so
fold-to-fold variation reflects *which* female subjects a fold received, not how
many.

## Stage 2: shared settings, framework training recipes

Every arm shares:

- ImageNet-pretrained backbone, **fine-tuned end to end** (no arm is frozen);
- 224 px input; up to 300 epochs with early stopping at patience 100;
- Equation 2 class weighting; one seed reaching every source of randomness;
- mixed precision throughout — Ultralytics AMP for the YOLO arms, torch autocast
  for ViT-B/16, Keras `mixed_float16` (softmax output in float32) for the four
  Keras arms — which is also what lets every backbone be fine-tuned at its
  reference batch size on a 12 GB GPU;
- each backbone receives the input preprocessing it was pretrained with, applied
  identically when training and when predicting.

The rest is each framework's standard training recipe, recorded in every result
unit:

- **optimizer**: the four Keras arms use Adam at 1e-4; ViT-B/16 uses AdamW at
  1e-4 (weight decay 0.05); the YOLO arms use the baseline hyperparameters of
  `protocol/baseline_hyp.yaml` with AdamW named explicitly;
- **online augmentation**: Ultralytics' classification defaults for the YOLO arms
  (RandAugment, random erasing, random resized crop, HSV jitter, horizontal
  flip); horizontal flip for ViT-B/16; none for the Keras arms;
- **input geometry**: the YOLO arms resize the shorter side and centre-crop a
  square; the other arms resize the whole image to 224 × 224;
- **early stopping and the restored checkpoint**: validation accuracy for the
  YOLO arms and ViT-B/16, validation loss for the Keras arms;
- **batch size and head**: fixed per architecture.

A row of Table 2 is therefore an architecture trained with its framework's
standard recipe. Each architecture is tested against YOLO26n on the same
out-of-fold cases (see Reporting). Pretrained weights are pinned by checksum
(`envs/models.sha256`); the ViT checkpoint is pinned by tag
(`vit_base_patch16_224.augreg2_in21k_ft_in1k`).

## Image size

224 px for the screening stages 2–3 (Tables 2–5); 448 px for the tuned model in
stages 5–7 (Tables 6–8). Stages 3 and 5–7 start from the same ImageNet
classification checkpoint, `yolo26n-cls.pt` for the nano scale, so the model
that was screened is the model that is tuned and delivered.

## Class weighting: Equation 2, with and without

Equation 2 of the manuscript,

    w_i = N / (C · n_i)

is applied uniformly to every arm of every stage. Its count-weighted mean is
exactly 1, so torch's weighted-mean loss and Keras' `class_weight` put the loss
on the same scale — and the learning rate means the same thing — in every
framework. Stage 6 runs the reported configuration with and without it and
compares the two on the minority (female) classes and macro-F1, read against
the fold-to-fold noise. Weighting has no other setting.

## Every training run names its optimizer

Ultralytics' `optimizer='auto'` discards `lr0` and `momentum`
(`engine/trainer.py:976` logs this) and picks MuSGD at 0.01 above 10,000
iterations, otherwise AdamW at 0.002·5/(4+nc) — so a short fold and a long
final retrain would run different optimizers at different rates.
`protocol/runner.py` always names the optimizer, and `preflight.py` verifies it
two independent ways before any long job:

1. the optimizer line Ultralytics emits from `build_optimizer`, which reports
   what was actually constructed; and
2. inverting the annealed learning-rate trace in `results.csv`:

       effective_lr0 = final_lr / ((1 - (n-1)/n)·(1 - lrf) + lrf)

`args.yaml` is not a valid source for this: it records what was *passed*.

## Two numbers for cross-validation, always

Each fold's headline Top-1 uses `best.pt`, the checkpoint at the epoch of peak
accuracy **on the very split it is then scored against** — a maximum over epochs
on the evaluation data. Every cross-validation result therefore reports both the
best-epoch and the fixed-endpoint figure, and the gap between them.

## Augmentation

Offline augmentation (Albumentations) expands a fold's training split only; the
held-out fold is never augmented. It is seeded through Albumentations' own
generator, never writes into its input, and records the exact counts and library
versions in `_augmentation_manifest.json`.

## Hyperparameter search (stage 5)

A genetic algorithm with Ultralytics' evolution operators — fitness-weighted
BLX-α crossover over the nine best candidates and multiplicative log-normal
mutation — re-implemented in-process so that every candidate is scored by the
same 5-fold cross-validation, with the Equation 2 loss attached. (Ultralytics'
own tuner scores one split and trains each candidate in a subprocess that never
sees the loss.) 100 candidates, 30 epochs per fold, objective out-of-fold case
macro-F1; candidate 0 is the documented baseline. The search space holds only
parameters a classification run applies.

## Final model (stage 7)

Trained on the whole pool for the stage-6 budget, early stopping disabled, and
`last.pt` taken — no decision depends on a metric computed over training images.
Five seeds, declared above; each is evaluated once on the test partition.

## Identical execution on several machines

Units of work are split across identical machines and merged afterwards
(`docs/WORK_SPLIT.md`). What makes their numbers comparable:

- environments built from lockfiles (`envs/*.lock`), weights and data verified
  by checksum, nothing downloaded at runtime;
- one seed passed explicitly to every framework, deterministic kernels
  (`protocol/determinism.py`; Ultralytics `deterministic=True`) — two runs of the
  same unit give bit-identical per-epoch results;
- every unit stores the fingerprint of the code commit, environment, data and
  weights it ran with (`protocol/fingerprint.py`), and `protocol/aggregate.py`
  lists any unit whose fingerprint departs from the reference.

## Reporting

- Proportions measured once on a fixed set get **Wilson** intervals.
- Macro-F1 gets a **subject-level bootstrap** interval (subjects resampled, not
  cases, since a subject's skull and pelvis are not independent).
- Fold means get **Student-t** intervals, with the caveat that folds share
  training data and are not independent, so the interval understates the
  uncertainty (Bengio & Grandvalet 2004).
- Standard deviations use **ddof = 1** throughout.
- Two configurations scored on the same out-of-fold cases are compared on the
  **pairs**: a paired subject-level bootstrap of the macro-F1 difference (95%
  interval and two-sided p) and an exact **McNemar** test on case accuracy. The
  six architectures tested against YOLO26n in Table 2 are one family, adjusted by
  **Holm**; the weighting ablation is a single comparison.
- The soft-voting sweep over K is measured **out of fold** on the pool. Every
  case in the 46-case test split has exactly 11 projections, so a K = 11 row
  would sample nothing and its standard deviation would be structurally zero.

## Running it

```bash
source ./env.sh
python code/6_kfold_cross_validation/preflight.py                       # before any unit

python code/2_baseline_architecture_comparison/run_comparison.py --arch <arch>   # x7
python code/3_model_size_and_augmentation/run_grid.py --scales <s> --conditions <c> --tasks <t>   # x18
python code/protocol/aggregate.py --stage 2 3
python code/4_topsis_vikor_selection/rank_mcdm.py --task quaternary
python code/4_topsis_vikor_selection/rank_mcdm.py --task binary
python code/5_hyperparameter_optimization/tune_cv.py
python code/6_kfold_cross_validation/kfold.py --weighting eq2
python code/6_kfold_cross_validation/kfold.py --weighting none
python code/6_kfold_cross_validation/weighting_ablation.py
python code/7_final_training_and_evaluation/final_train.py --seed <S>    # x5
python code/7_final_training_and_evaluation/eval.py --seed <S>           # x5: the test read
python code/7_final_training_and_evaluation/voting_sensitivity.py
python code/7_final_training_and_evaluation/stats_report.py
python code/protocol/aggregate.py --all
python code/8_grad_cam/gradcam.py --input <images>
```

Stages are sequential (2 → 3 → 4 → 5 → 6 → 7); units within a stage are
independent. Stage 2's Keras arms run in the `iml-tf` environment, which
`run_comparison.py` invokes itself.
