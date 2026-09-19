# Stage 1 — preprocessing

Two things live here: the chain that turns the DICOM archive into the PNG corpus,
and the tools that check and flatten the corpus the rest of the pipeline reads.

## What the images are

Not CT slices. Every image is one frame of a **VRT radial series**: a
turntable that the syngo.via workstation rendered and stored as 8-bit RGB
Secondary Capture (`DERIVED\SECONDARY\AXIAL\VRT\CSAMANIPULATED\RADIAL`, SOP class
`1.2.840.10008.5.1.4.1.1.7`). There is no Hounsfield data, no
`RescaleSlope`/`RescaleIntercept` and no window, so there is no windowing and no
MIP anywhere in this pipeline.

```
22 PNGs per subject = 2 regions (Crânio, Pelve) x 11 angular frames
11 frames           = the manually chosen frontal frame (pivot) +/- 5
```

## The pixel path

Each frame is rendered by `render_core.render` with its defaults, which is the
path every corpus image went through:

1. per-channel 2nd–98th percentile stretch to 8 bits;
2. **CLAHE** (clip limit 2.0, 8x8 tiles) on the L channel of LAB;
3. longest side capped at 1024 px, aspect ratio preserved, no padding;
4. frames failing four quality gates (non-black fraction, entropy, peak-to-peak
   contrast, variance) are dropped.

This is verified, not assumed: all 3036 corpus images are byte-identical to the
output of `build_dataset.py --mode corpus` over the pivot windows.
`--mode passthrough` (no stretch, no CLAHE, InstanceNumber order) is provided for
comparison and was not used.

## The chain

```
index_dicom.py      Phase 0: header-only index of the archive, grouped by SeriesInstanceUID
build_pivots.py     Phase 1: resolves the manual pivot list against the index -> pivots.csv
build_dataset.py    Phase 2: renders each pivot's 11-frame window (render_core.py)
split_dataset.py    seeded, sex-stratified split by individual (PatientID), 75/10/15
test_pipeline.py    tests over the chain and its tables
```

The corpus is fixed by `manifests/dataset_140.csv` and `envs/dataset.sha256`.

**The chain is reference code here: it needs the source DICOM archive**, which
is not distributed. Set `IML_DICOM` to run it. Its index tables and the pivot
list carry PatientID, StudyDate and DICOM UIDs, so they are read from and written
to the private package (`$IML_PRIVATE/provenance`, see `protocol.paths.provenance`),
never to this repository. `lista_pivos.txt` — 289 lines, the forensic
specialist's choice of the frontal frame of each series — is the one human
annotation in the pipeline and cannot be regenerated from the data.

## What every machine runs

```bash
python code/1_data_preprocessing/verify_data.py       # the corpus is byte-identical to the study's
python code/1_data_preprocessing/test_pipeline.py     # chain tests (some need the private package)
```

`verify_data.py` checks the unpacked data package against the public manifest
(split, sex, subject, region, file for every image) and the aggregate SHA-256,
and fails on any missing, extra or altered image.

`flatten_4class.py` converts a split into the flat class directories
Ultralytics reads. Cross-validation does not use it — `protocol/cv_harness.py`
materialises its own per-fold trees — so it serves the held-out evaluation in
stage 7 and anything that needs a flat view of one split.
