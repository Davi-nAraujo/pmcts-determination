# Sex determination from post-mortem CT of the skull and pelvis — code

Code and result files for *Biological Sex Determination in Cadavers Using Deep
Learning Algorithms from Computed Tomography Images of Pelvis and Skull*
(IEEE Access, manuscript Access-2026-30215).

This repository reproduces the **revised manuscript** (second submission): 140
subjects, with every experiment re-run on the corrected cohort. The preprint
[arXiv:2606.22515](https://arxiv.org/abs/2606.22515) v1 is the original
submission (141 subjects). Its training set contained one subject also present
in the test set, so its numbers are superseded by the revised manuscript and by
the files here.

Volume-rendered projections of the skull and pelvis of autopsied decedents are
classified by region and sex (quaternary formulation). The 11 projections of
each region are fused into one case prediction by soft voting (Equation 1), and
training is weighted by inverse class frequency (Equation 2).

## Cohort

Decedents autopsied at the Aristoclides Teixeira Institute of Forensic Medicine
(IMLAT), Goiânia, with a post-mortem CT volume rendering of the skull and/or
pelvis (article Tables 1–2).

| | subjects | female | male | images |
|---|---:|---:|---:|---:|
| train | 104 | 28 | 76 | 2244 |
| val | 13 | 3 | 10 | 286 |
| **development pool** | **117** | **31** | **86** | **2530** |
| **test (held out)** | **23** | **7** | **16** | **506** |
| total | 140 | 38 | 102 | 3036 |

136 subjects have both regions and 4 have one, giving 276 cases (subject ×
region), 46 of them in the test partition. Each region is 11 frames centred on
the frontal view. The split is by individual, seeded and stratified by sex.
`manifests/dataset_140.csv` lists every image.

Pixel path (stage 1): 2nd–98th percentile stretch, CLAHE (clip 2.0, 8×8 tiles)
and a 1024 px cap, applied to the workstation's rendering. See
`code/1_data_preprocessing/README.md`.

## Protocol in one paragraph

These choices are made inside the 117-subject development pool, by
subject-level, sex-stratified 5-fold cross-validation:

- the architecture screening, which selected YOLO26 (stage 2, Table 5);
- the hyperparameter search (stage 5, Table 9);
- the variability analysis of the final configuration (stage 6, Table 10).

The comparison of YOLO26 scales, augmentation policies and class formulations
(stage 3) was trained on the training partition and **ranked on the test
partition** (stage 4, Tables 6–8, Fig. 4), as the article states in Sections
III-E and IV-B. The final model (stage 7) is trained on the whole pool and
evaluated on the test partition (Table 11, Fig. 5). The details, and every point
where the run departed from the pre-declared plan, are in
**`docs/METHODOLOGY.md`**.

## Where each result of the article comes from

| Article | Stage | File(s) |
|---|---|---|
| Tables 1–2 | 1 | `manifests/dataset_140.csv` |
| Table 3 (environment) | — | `envs/*.lock`, `envs/reference_fingerprint.json` |
| Table 5 | 2 | `results/2_baseline_architecture_comparison/table2.json`*, `*/oof_predictions.npz` |
| Table 6, Fig. 4, Section IV-B | 3 | `results/4_topsis_vikor_selection/test_metrics_{quaternary,binary}.json` |
| Tables 7–8 | 4 | `results/4_topsis_vikor_selection/mcdm_test_{quaternary,binary}.json` |
| Table 9, Section IV-C | 5 | `results/5_hyperparameter_optimization/TUNED_HP_partial_71of100.yaml`, `ga_search/search_trace.json` |
| Table 10, Section IV-D | 6 | `results/6_kfold_cross_validation/eq2/` |
| Section III-B (soft vote vs. K) | 6–7 | `results/7_final_training_and_evaluation/voting_sensitivity.json` |
| Table 11, Fig. 5, Section IV-E | 7 | `results/7_final_training_and_evaluation/seed_42/test_eval/`, `stats_report.json` |
| Figs. 6–9 | 8 | `code/8_grad_cam/`, `results/8_grad_cam/figures/manifest.json` |

\* The file names `table2.json` and the `"table"` labels inside some result files
date from before the manuscript's tables were renumbered. So does the field
`"predeclared"` in the stage-2 files: YOLO26n was selected by this screening, not
declared in advance (see `docs/METHODOLOGY.md`). The content is what the
article's table reports.

Notes on what the repository holds beyond the article:

- **Stage 3.** The per-run training traces of the 18 test-partition runs the
  article reports are pending. An earlier cross-validated run of the same grid,
  made under the original plan and superseded, is not part of this release. It
  remains in the repository history (commit aadfa86).
- **Stage 5.** The genetic search was budgeted at 100 iterations and stopped
  after iteration 70: the baseline plus 70 candidates, as Section IV-C reports.
- **Stage 6.** `none/` and `weighting_ablation.json` hold the same
  cross-validation without Equation 2 weighting, for comparison.
- **Stage 7.** The delivered model is seed 42, the seed used in every other
  stage of the study (`IML_SEED`). It was declared in advance
  (`docs/METHODOLOGY.md`) and is the model the article reports. The same configuration
  was also trained with four other seeds:

  | seed | test images correct (of 506) | test cases correct (of 46) |
  |---|---:|---:|
  | **42 (delivered, Table 11)** | **491** | **45** |
  | 43 | 481 | 44 |
  | 44 | 474 | 44 |
  | 45 | 474 | 43 |
  | 46 | 486 | 45 |
  | mean of five | 481.2 (95.10%) | 44.2 (96.09%) |

## Layout

```
code/
  protocol/                              shared: folds, Eq. 1 fusion, Eq. 2 weights, metrics,
                                         training runner, units of work, fingerprints, aggregation
  1_data_preprocessing/                  DICOM -> PNG chain (reference), corpus verification
  2_baseline_architecture_comparison/    7-architecture benchmark, 5-fold CV          (Table 5)
  3_model_size_and_augmentation/         3 sizes x 3 augmentations x 2 tasks, test    (Table 6, Fig. 4)
  4_topsis_vikor_selection/              multi-criteria ranking (rank_mcdm_test.py)   (Tables 7-8)
  5_hyperparameter_optimization/         genetic search, 5-fold CV                    (Table 9)
  6_kfold_cross_validation/              reported CV, weighting comparison            (Table 10)
  7_final_training_and_evaluation/       final model x 5 seeds, test evaluation       (Table 11, Fig. 5)
  8_grad_cam/                            interpretability                             (Figs. 6-9)
docs/          METHODOLOGY.md (the protocol and its departures), SETUP.md, WORK_SPLIT.md
envs/          lockfiles, environment setup, reference fingerprint, weight and data checksums
manifests/     the corpus, image by image (public columns only)
results/       one directory per stage, one subdirectory per unit of work
```

Stages are numbered by dependency and run in order. Within a stage, units are
independent and can run on different machines.

## Running

Setup (clone, data package, environments, verification) is in
**`docs/SETUP.md`**. In short:

```bash
envs/setup_envs.sh                                 # iml-torch and iml-tf, from the locks
source ./env.sh
python code/1_data_preprocessing/verify_data.py    # the corpus is the study's, byte for byte
python code/protocol/check_environment.py          # this machine matches the reference
python code/protocol/test_protocol.py              # protocol tests, no GPU
python code/6_kfold_cross_validation/preflight.py  # 5-epoch probe of the real configuration
```

The full sequence of commands is at the end of `docs/METHODOLOGY.md`. How the
work is divided into units and merged is in **`docs/WORK_SPLIT.md`**.

## Not in this repository

- **The images.** They are not redistributable.
- **Identifying material**: the DICOM index and pivot tables, which carry
  PatientID, StudyDate and DICOM UIDs, and the per-image hashes. They travel in
  the private package with the data and are read through `IML_PRIVATE`.
- **Weights.** Pretrained backbones ship with the data package, pinned by
  `envs/models.sha256`. Trained weights are regenerated by running the pipeline.

## License and citation

Code under the MIT License (`LICENSE`). Please cite the article (`CITATION.cff`).
