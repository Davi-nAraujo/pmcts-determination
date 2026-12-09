# Work split — units, owners, merging

The GPU work is divided into **units of work** (`code/protocol/units.py`). A unit is
one configuration across all five folds — or, in stage 3, one fixed-split
training run, and in stage 7, one seed of the final model — and always runs start to finish on one machine. Each unit writes only its
own directory, `results/<stage>/<unit>/`, so units from different machines merge
by committing those directories; the stage tables are then built from all of
them by `python code/protocol/aggregate.py --all`.

**Stages are sequential** — 2 → 3 → 4 → 5 → 6 → 7 — because each consumes the
previous one's output (stage 4 ranks stage 3's units; stages 6 and 7 read
stage 5's `TUNED_HP.yaml`). Parallelism exists only within a stage.

Before taking a unit: `docs/SETUP.md` steps 1–6 pass on your machine, the tree
is clean, and `IML_MACHINE` is set. After finishing it: `git add` the unit
directory, commit, push. If a unit is interrupted, run the same command again —
finished folds are reused, and the unit's `fingerprint.json` records every
invocation that contributed to it.

GPU-hour estimates are measured per epoch on the reference machine (RTX A2000
12 GB) and are upper bounds: stages 2 and 3 stop early (patience 100), so most units will
use fewer than 300 epochs.

## Stage 2 — architecture benchmark (7 units)

`python code/2_baseline_architecture_comparison/run_comparison.py --arch <unit>`

| unit | framework | s / epoch (fold) | est. GPU-h (≤ 300 ep × 5) | owner |
|---|---|---:|---:|---|
| `yolo26n` | Ultralytics | ~4 | ≤ 2 | |
| `yolo11n` | Ultralytics | ~4 | ≤ 2 | |
| `vgg16` | Keras (iml-tf) | ~15 | ≤ 7 | |
| `efficientnetv2b0` | Keras (iml-tf) | ~21 | ≤ 9 | |
| `convnext_tiny` | Keras (iml-tf) | ~21 | ≤ 9 | |
| `resnet50` | Keras (iml-tf) | ~24 | ≤ 10 | |
| `vitb16` | timm | ~32 | ≤ 14 | |

Stage 2 totals at most ~53 GPU-hours; every arm fine-tunes its whole backbone,
in mixed precision.

## Stage 3 — size × augmentation × task (18 units)

`python code/3_model_size_and_augmentation/run_grid.py --scales <s> --conditions <c> --tasks <t>`
— unit name `<s>_<c>_<t>`. This is the protocol the article reports (Section IV-B):
each cell is trained on the training partition, early-stopped on the validation
partition (up to 300 epochs, patience 100, 224 px, batch 32, automatic optimizer)
and evaluated once on the test partition. A unit is one training run, not five
folds.

An earlier cross-validated run of the same grid (original plan, superseded) is
not part of this release; it remains in the repository history (commit aadfa86).

| units | count |
|---|---:|
| `{nano,small,medium}_augyolo_{quaternary,binary}` (online only) | 6 |
| `{nano,small,medium}_{onlyours,bothaug}_{quaternary,binary}` (5× offline) | 12 |

## Stage 4 — TOPSIS / VIKOR (CPU, minutes)

`python code/4_topsis_vikor_selection/rank_mcdm_test.py --task quaternary` (and `--task binary`).
It reads the compiled test metrics `results/4_topsis_vikor_selection/test_metrics_<task>.json`
and writes `mcdm_test_<task>.json` (Tables 7–8). `rank_mcdm.py` is the
cross-validated variant of the original plan. It is not used by the article,
but `rank_mcdm_test.py` imports its TOPSIS and VIKOR functions.

## Stage 5 — hyperparameter search (1 unit, sequential)

`python code/5_hyperparameter_optimization/tune_cv.py` — unit `ga_search`.
Budgeted at 100 candidates × 5 folds × 30 epochs at 448 px; the run reported
in the article stopped after iteration 70 (`TUNED_HP_partial_71of100.yaml`). The search is sequential by
nature (each candidate is bred from the ones before it), so it runs on one
machine; `--resume` continues an interrupted search exactly where it stopped.

| unit | est. GPU-h | owner |
|---|---:|---|
| `ga_search` | ~30 (≈6.5 s/epoch at 448 px × 30 epochs × 5 folds × 100) | |

## Stage 6 — reported cross-validation (2 units)

`python code/6_kfold_cross_validation/kfold.py --weighting <unit>`, then
`python code/6_kfold_cross_validation/weighting_ablation.py` once both exist.

| unit | est. GPU-h | owner |
|---|---:|---|
| `eq2` (Table 10) | ~1 | |
| `none` (ablation) | ~1 | |

## Stage 7 — final model × 5 seeds (5 units)

`python code/7_final_training_and_evaluation/final_train.py --seed <S>`, then
`python code/7_final_training_and_evaluation/eval.py --seed <S>` — unit `seed_<S>`.
Seed 42 is the delivered model, the one the article reports (Table 11).

| unit | est. GPU-h | owner |
|---|---:|---|
| `seed_42` | ~0.3 | |
| `seed_43` | ~0.3 | |
| `seed_44` | ~0.3 | |
| `seed_45` | ~0.3 | |
| `seed_46` | ~0.3 | |

Then, on any one machine with every unit merged:

```bash
python code/7_final_training_and_evaluation/voting_sensitivity.py
python code/7_final_training_and_evaluation/stats_report.py
python code/protocol/aggregate.py --all
```

`aggregate.py` lists any missing unit and any unit run on a dirty tree, from a
different commit, or in an environment that differed from its lock. A table is
final only when it reports `complete: True`.
