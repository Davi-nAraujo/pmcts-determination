"""Cheap pre-GPU-hours check that the configuration is real.

Trains a few epochs on one fold and then verifies, from artifacts the trainer
wrote rather than from what we passed it, that:

  1. the named optimizer took effect and `lr0` was NOT silently replaced;
  2. the weighted loss was actually attached;
  3. the seed and deterministic mode reached Ultralytics;
  4. nothing was downloaded: models/ matches envs/models.sha256 and no file
     appeared in the working directory;
  5. the fold pool is the expected size and no test subject is in it.

Check (1) is the reason this file exists. `args.yaml` records the value that was
*passed*, which Ultralytics' `optimizer='auto'` path then discards, so anyone
auditing `args.yaml` alone can reach the wrong conclusion. The honest sources
are the optimizer line `build_optimizer` logs and the annealed learning-rate
trace in `results.csv`, which the trainer writes per epoch:

    effective_lr0 = final_lr / ((1 - (n-1)/n) * (1 - lrf) + lrf)

Run it before every long job:

    python code/6_kfold_cross_validation/preflight.py
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

from protocol import cv_harness as cv
from protocol import fingerprint, paths, runner

EXPECTED_POOL = 117   # 104 train + 13 val subjects in dataset_final_140pacientes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # 5 epochs, not 2: the learning-rate cross-check is only valid once the run
    # has left warmup (warmup_epochs is 3.0 in the baseline).
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=224, help="small for speed; stages 5-7 use 448")
    parser.add_argument("--keep", action="store_true", help="do not delete the scratch run")
    args = parser.parse_args()

    problems: list[str] = []

    # --- structural checks, no GPU ------------------------------------------
    print("== fold structure ==")
    folds = cv.make_folds()
    leakage = cv.verify_no_test_leakage(folds=folds)
    pool = leakage["pool_subjects"]
    print(f"  pool subjects        {pool}")
    print(f"  test subjects        {leakage['test_subjects']}")
    print(f"  overlap              {leakage['overlap'] or 'none'}")
    if pool != EXPECTED_POOL:
        problems.append(f"pool is {pool} subjects, expected {EXPECTED_POOL}")

    print("\n== pretrained weights ==")
    weights = fingerprint.models()
    print(f"  models/ vs envs/models.sha256: {weights['files']} files, "
          f"{'all match' if weights['all_match'] else weights['problems']}")
    if not weights["all_match"]:
        problems.append(f"model files: {weights['problems']}")

    # --- train a few epochs -------------------------------------------------
    print("\n== training probe ==")
    work = paths.work("preflight")
    fold = folds[0]
    fold_root = cv.materialize(fold, work, task=cv.QUATERNARY)

    hyp = runner.load_hyp()
    config = runner.TrainConfig(epochs=args.epochs, batch=args.batch, imgsz=args.imgsz, hyp=hyp)
    print(f"  model                {config.model}")
    print(f"  optimizer            {config.optimizer}")
    print(f"  lr0 passed           {hyp['lr0']}")
    print(f"  seed                 {config.seed}")

    cwd_before = set(os.listdir("."))
    log_path = work / "probe.log"
    print("  (training output -> probe.log)")
    weights_dir = runner.train_fold(
        config, fold_root, project=work / "run", name="probe", log_path=log_path
    )
    appeared = sorted(set(os.listdir(".")) - cwd_before)

    # --- verify from what the trainer wrote ---------------------------------
    print("\n== verification against written artifacts ==")
    run_dir = weights_dir.parent
    log_text = log_path.read_text(encoding="utf-8", errors="replace")

    # (1) The authoritative check: the optimizer Ultralytics actually built.
    built = runner.parse_optimizer(log_text)
    if built is None:
        problems.append("could not find the optimizer line in the trainer log")
    else:
        print(f"  optimizer built      {built['optimizer']}(lr={built['lr']}, momentum={built['momentum']})")
        if built["optimizer"].lower() != config.optimizer.lower():
            problems.append(f"built {built['optimizer']}, configured {config.optimizer}")
        if built["lr"] is not None and abs(built["lr"] - hyp["lr0"]) / hyp["lr0"] > 1e-6:
            problems.append(f"built lr {built['lr']} != configured lr0 {hyp['lr0']} "
                            f"— the configuration is being overridden")

    # Cross-check against the annealed trace. Skipped automatically while the
    # run is still inside warmup.
    summary = runner.epoch_summary(run_dir / "results.csv")
    print(f"  final lr             {summary.get('final_lr'):.8g}")
    if summary.get("lr0_recoverable"):
        effective = summary.get("effective_lr0", float("nan"))
        print(f"  effective lr0        {effective:.8g}   (inverted from the annealed trace)")
        if abs(effective - hyp["lr0"]) / hyp["lr0"] > 0.05:
            problems.append(f"trace implies lr0 {effective:.6g}, configured {hyp['lr0']}")
    else:
        print(f"  effective lr0        not recoverable ({args.epochs} epochs vs "
              f"warmup_epochs={summary.get('warmup_epochs')}) — skipped")

    # (2) The weighted loss must have been attached in-process.
    if "class weights (Eq. 2)" in log_text:
        line = next(l.strip() for l in log_text.splitlines() if "class weights (Eq. 2)" in l)
        print(f"  {line}")
    else:
        problems.append("weighted loss was not attached — no class-weight line in the log")

    # (3) Seed and determinism, as the trainer recorded them.
    import yaml
    written = yaml.safe_load((run_dir / "args.yaml").read_text(encoding="utf-8"))
    print(f"  args.yaml optimizer  {written.get('optimizer')}")
    print(f"  args.yaml seed       {written.get('seed')}   deterministic {written.get('deterministic')}")
    if str(written.get("optimizer")).lower() == "auto":
        problems.append("args.yaml records optimizer=auto; lr0 and momentum are being discarded")
    if written.get("seed") != paths.seed():
        problems.append(f"trainer seed {written.get('seed')} != IML_SEED {paths.seed()}")
    if written.get("deterministic") is not True:
        problems.append("trainer did not run in deterministic mode")
    for key in ("auto_augment", "erasing"):
        print(f"  args.yaml {key:10s} {written.get(key)}")

    # (4) Nothing fetched at runtime.
    if appeared:
        problems.append(f"files appeared in the working directory during training: {appeared}")
    else:
        print("  working directory    unchanged (nothing downloaded)")

    if not args.keep:
        shutil.rmtree(work, ignore_errors=True)

    print()
    if problems:
        for p in problems:
            print(f"  FAIL  {p}")
        print(f"\nVERDICT: {len(problems)} problem(s). Do not start a long run.")
        return 1
    print("VERDICT: configuration is real — named optimizer applied, weighted loss attached, "
          "seeded, nothing downloaded, no test leakage.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
