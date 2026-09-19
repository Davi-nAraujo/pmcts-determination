"""Is this machine the reference machine, for every purpose that affects a number?

Compares this machine's fingerprint (protocol/fingerprint.py) — GPU model, NVIDIA
driver, CUDA and cuDNN as each framework sees them, Python, every installed
package against the lock, the dataset digest and every weight file — with the
committed `envs/reference_fingerprint.json`. Run it after `envs/setup_envs.sh`
and before any unit; every unit also stores its own fingerprint, so a machine
that drifts later is still visible in the results.

    python code/protocol/check_environment.py
    python code/protocol/check_environment.py --write-reference   # maintainers only
"""

from __future__ import annotations

import argparse
import json
import sys

from protocol import fingerprint, units

REFERENCE = fingerprint.ENVS_DIR / "reference_fingerprint.json"


def comparable(fp: dict, tf: dict | None) -> dict:
    """The fields that must be identical on every machine that produces results."""
    view = {
        "gpu": fp["gpu"]["name"],
        "driver": fp["gpu"]["driver"],
        "python": fp["python"],
        "torch": fp["framework"]["version"],
        "torch_cuda": fp["framework"]["cuda"],
        "torch_cudnn": fp["framework"]["cudnn"],
        "iml-torch_matches_lock": fp["packages"]["matches_lock"],
        "dataset_sha256": fp["dataset"]["sha256"],
        "dataset_images": fp["dataset"]["images"],
        "models_match_manifest": fp["models"]["all_match"],
    }
    if tf and "framework" in tf:
        view.update({
            "tensorflow": tf["framework"]["version"],
            "tensorflow_cuda": tf["framework"]["cuda"],
            "tensorflow_cudnn": tf["framework"]["cudnn"],
            "tensorflow_gpu_visible": tf["framework"]["gpu_visible"],
            "iml-tf_python": tf["python"],
            "iml-tf_matches_lock": tf["packages"]["matches_lock"],
        })
    else:
        view["tensorflow"] = None
    return view


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write-reference", action="store_true",
                        help="record this machine as the reference (maintainers only)")
    args = parser.parse_args()

    fp = fingerprint.collect()
    tf = units.tensorflow_fingerprint()
    view = comparable(fp, tf)

    print(f"machine    {fp['machine']}")
    print(f"commit     {fp['code'].get('commit') or 'none (not a git checkout)'}"
          f"{' (dirty)' if fp['code'].get('dirty') else ''}")
    for k, v in view.items():
        print(f"  {k:26s} {v}")
    if fp["packages"]["differs"] or fp["packages"]["not_in_lock"]:
        print(f"  iml-torch vs lock: differs {fp['packages']['differs']}, "
              f"not in lock {fp['packages']['not_in_lock']}")
    if tf and tf.get("packages") and not tf["packages"]["matches_lock"]:
        print(f"  iml-tf vs lock: differs {tf['packages']['differs']}, "
              f"not in lock {tf['packages']['not_in_lock']}")

    if args.write_reference:
        REFERENCE.write_text(json.dumps(view, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {REFERENCE.relative_to(fingerprint.ENVS_DIR.parent)}")
        return 0

    if not REFERENCE.exists():
        raise SystemExit(f"{REFERENCE} not found")
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    differences = {k: {"reference": reference.get(k), "here": view.get(k)}
                   for k in sorted(set(reference) | set(view)) if reference.get(k) != view.get(k)}

    print()
    for warning in fingerprint.warnings(fp):
        print(f"  NOTE  {warning}")
    if differences:
        for k, d in differences.items():
            print(f"  FAIL  {k}: reference {d['reference']!r}, here {d['here']!r}")
        print(f"\nVERDICT: this machine differs from the reference in {len(differences)} "
              f"respect(s). Results from it would not be comparable.")
        return 1
    print("VERDICT: this machine matches the reference fingerprint.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
