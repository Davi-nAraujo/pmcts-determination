"""Verify that the corpus on this machine is exactly the corpus of the study.

The runs are split across several machines, so each must train on byte-identical images.
This checks the unpacked data package against two committed files:

    manifests/dataset_140.csv   one row per image: split, sex, subject, region, file
    envs/dataset.sha256         one SHA-256 over every image's path and content

and fails on any missing, extra, renamed or altered image. The per-file hashes
are not public; if the private package is present
($IML_PRIVATE/provenance/dataset_140_sha256.csv) a failing digest is traced to
the individual files that differ.

    python code/1_data_preprocessing/verify_data.py
    python code/1_data_preprocessing/verify_data.py --write   # maintainers: regenerate all three
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from protocol import dataset as ds
from protocol import fingerprint, paths

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "manifests" / "dataset_140.csv"
DIGEST = ROOT / "envs" / "dataset.sha256"
COLUMNS = ["split", "sex", "subject", "region", "file"]

EXPECTED = {"subjects": 140, "images": 3036,
            "train": 104, "val": 13, "test": 23}


def private_hashes() -> Path:
    return paths.private() / "provenance" / "dataset_140_sha256.csv"


def manifest_rows(root: Path) -> list[dict]:
    rows = []
    for path in fingerprint.corpus_files(root):
        parts = fingerprint.relative_name(path, root).split("/")
        if len(parts) != 5:
            raise ds.CorpusError(f"unexpected depth: {'/'.join(parts)} "
                                 f"(expected split/sex/subject/region/file)")
        rows.append(dict(zip(COLUMNS, parts)))
    return rows


def read_manifest() -> list[dict]:
    with open(MANIFEST, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def key(row: dict) -> str:
    return "/".join(row[c] for c in COLUMNS)


def write(root: Path) -> int:
    rows = manifest_rows(root)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    hashes = fingerprint.file_hashes(root)
    digest = fingerprint.aggregate_digest(hashes)
    DIGEST.write_text(
        "# SHA-256 over the sorted `path<TAB>sha256` lines of every image; see\n"
        "# code/1_data_preprocessing/verify_data.py. <digest>  <corpus>  <images>\n"
        f"{digest}  {root.name}  {len(hashes)}\n", encoding="utf-8")

    target = private_hashes()
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["path", "sha256"])
        writer.writerows(hashes)

    print(f"wrote {MANIFEST.relative_to(ROOT)} ({len(rows)} images)")
    print(f"wrote {DIGEST.relative_to(ROOT)} ({digest})")
    print(f"wrote {paths.portable(str(target))} (private)")
    return 0


def verify(root: Path) -> int:
    problems: list[str] = []

    # --- structure against the manifest: fast, no hashing ----------------------
    on_disk = {key(r) for r in manifest_rows(root)}
    listed = {key(r) for r in read_manifest()}
    missing, extra = sorted(listed - on_disk), sorted(on_disk - listed)
    print(f"manifest   {len(listed)} images listed, {len(on_disk)} on disk")
    if missing:
        problems.append(f"{len(missing)} image(s) missing, e.g. {missing[:3]}")
    if extra:
        problems.append(f"{len(extra)} image(s) not in the manifest, e.g. {extra[:3]}")

    # --- census -------------------------------------------------------------------
    census = ds.describe(root)
    subjects = sum(v["subjects"] for v in census.values())
    images = sum(v["images"] for v in census.values())
    print(f"census     {subjects} subjects, {images} images; "
          + ", ".join(f"{s} {v['subjects']}" for s, v in census.items()))
    for name, want in EXPECTED.items():
        got = {"subjects": subjects, "images": images}.get(name, census.get(name, {}).get("subjects"))
        if got != want:
            problems.append(f"{name}: {got}, expected {want}")

    # --- content ------------------------------------------------------------------
    hashes = fingerprint.file_hashes(root)
    digest = fingerprint.aggregate_digest(hashes)
    reference = fingerprint.read_digest_file(DIGEST)
    same = digest == reference.get("sha256")
    print(f"content    sha256 {digest[:16]}… {'matches' if same else 'DIFFERS FROM'} envs/dataset.sha256")
    if not same:
        problems.append("aggregate SHA-256 differs from envs/dataset.sha256")
        if private_hashes().exists():
            with open(private_hashes(), encoding="utf-8", newline="") as fh:
                expected = {r["path"]: r["sha256"] for r in csv.DictReader(fh)}
            altered = sorted(p for p, h in hashes if p in expected and expected[p] != h)
            print(f"           {len(altered)} altered file(s): {altered[:10]}")
        else:
            print("           (private per-file hashes not present; cannot say which files differ)")

    print()
    if problems:
        for p in problems:
            print(f"  FAIL  {p}")
        print(f"\nVERDICT: the corpus at {paths.portable(str(root))} is NOT the study corpus.")
        return 1
    print("VERDICT: corpus verified — every image present, nothing extra, content identical.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=None, help="corpus root (default: IML_DATA)")
    parser.add_argument("--write", action="store_true",
                        help="regenerate the manifest, the digest and the private per-file hashes")
    args = parser.parse_args()
    root = args.data or paths.data()
    return write(root) if args.write else verify(root)


if __name__ == "__main__":
    sys.exit(main())
