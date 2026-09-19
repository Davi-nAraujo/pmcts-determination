# Work split — units, owners, merging

The GPU work is divided into **units of work** (`code/protocol/units.py`). A unit is
one configuration across all five folds — or, in stage 7, one seed of the final
model — and always runs start to finish on one machine. Each unit writes only its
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
— unit name `<s>_<c>_<t>`. Up to 300 epochs, early stopping at patience 100,
as in stage 2.

| units | s / epoch (fold) | est. GPU-h each | count |
|---|---:|---:|---:|
| `{nano,small,medium}_augyolo_{quaternary,binary}` (online only) | ~4 | ~2 | 6 |
| `{nano,small}_{onlyours,bothaug}_{quaternary,binary}` (5× offline) | ~20 | ~8.5 | 8 |
| `medium_{onlyours,bothaug}_{quaternary,binary}` (5× offline) | ~25 | ~10.5 | 4 |

Stage 3 totals about 120 GPU-hours, ~40 hours of wall-clock on three machines;
it is the long pole of the pipeline.

Owner column: assign in the table below as units are claimed.

| unit | owner | | unit | owner |
|---|---|---|---|---|
| `nano_augyolo_quaternary` | | | `nano_augyolo_binary` | |
| `small_augyolo_quaternary` | | | `small_augyolo_binary` | |
| `medium_augyolo_quaternary` | | | `medium_augyolo_binary` | |
| `nano_onlyours_quaternary` | | | `nano_onlyours_binary` | |
| `small_onlyours_quaternary` | | | `small_onlyours_binary` | |
| `medium_onlyours_quaternary` | | | `medium_onlyours_binary` | |
| `nano_bothaug_quaternary` | | | `nano_bothaug_binary` | |
| `small_bothaug_quaternary` | | | `small_bothaug_binary` | |
| `medium_bothaug_quaternary` | | | `medium_bothaug_binary` | |

## Stage 4 — TOPSIS / VIKOR (CPU, minutes)

`python code/4_topsis_vikor_selection/rank_mcdm.py --task quaternary` (and `--task binary`),
once all 18 stage-3 units are committed. Refuses to run on an incomplete grid.

## Stage 5 — hyperparameter search (1 unit, sequential)

`python code/5_hyperparameter_optimization/tune_cv.py` — unit `ga_search`.
100 candidates × 5 folds × 30 epochs at 448 px. The search is sequential by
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
| `eq2` (Table 7) | ~1 | |
| `none` (ablation) | ~1 | |

## Stage 7 — final model × 5 seeds (5 units)

`python code/7_final_training_and_evaluation/final_train.py --seed <S>`, then
`python code/7_final_training_and_evaluation/eval.py --seed <S>` — unit `seed_<S>`.
Seed 42 is the delivered model.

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
