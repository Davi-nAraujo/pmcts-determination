# Stage 3 — model scale × augmentation × class formulation

## What the article reports

Section IV-B, Tables 6–8 and Fig. 4 of the revised manuscript come from **18 fixed-split
runs**. There are 3 YOLO26 scales × 3 augmentation policies × 2 class formulations.
Each run:

- was trained on the **training partition** (104 subjects) and early-stopped on the
  **validation partition** (13 subjects);
- used up to 300 epochs, patience 100, 224 × 224 px and batch 32, with Ultralytics'
  automatic optimizer selection (`optimizer='auto'`);
- had its best-validation checkpoint evaluated **once on the test partition**
  (23 subjects, 506 images), at the image level.

The code is `code/3_model_size_and_augmentation/run_grid.py`. The per-configuration
test metrics, compiled from those runs, are in
`results/4_topsis_vikor_selection/test_metrics_{quaternary,binary}.json`. The
TOPSIS/VIKOR rankings of Tables 7–8 are in
`results/4_topsis_vikor_selection/mcdm_test_{quaternary,binary}.json`, produced by
`code/4_topsis_vikor_selection/rank_mcdm_test.py`.

As the article states (Sections III-E and IV-B), this is the one selection step
that used the test partition. The configuration carried forward was therefore
chosen with knowledge of test results.

> **Pending:** the per-run training traces of these 18 runs (`args.yaml`,
> `results.csv`, confusion matrices, `unit.json`) have not been committed yet.
> They are to be added as `results/3_model_size_and_augmentation/<cell>/`.

## Earlier cross-validated run

An earlier cross-validated run of the same grid, made under the original plan,
was superseded by the protocol above and plays no part in the article. It is
not part of this release and remains in the repository history (commit
aadfa86).
