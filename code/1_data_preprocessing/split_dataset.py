#!/usr/bin/env python3
"""
Train/val/test split by INDIVIDUAL, seeded and stratified by sex.

The unit of the split is the person, not the subject folder. Folders are grouped
into individuals by PatientID (connected components of the bipartite
folder <-> PatientID graph, built from the frames actually present), so that no
individual's images can fall on both sides of the split.

Individuals are then shuffled with a seeded generator, separately within each
sex, and cut 75 / 10 / 15 into train / val / test. With 38 female and 102 male
individuals that gives 28 / 3 / 7 and 76 / 10 / 16 — 104 / 13 / 23 subjects.

Folder-to-split assignments are checked for leakage before anything is copied,
and the plan (which carries no identifiers beyond subject labels) is written to
the provenance directory.

    python code/1_data_preprocessing/split_dataset.py --input <rendered> --output <split> --seed 42
"""
import argparse
import collections
import csv
import json
import os
import random
import shutil

from protocol import paths

RATIOS = (0.75, 0.10, 0.15)   # train, val, test


def individuals(index_csv, input_dir):
    """Group folders that share any PatientID (connected components)."""
    present = set()
    for dp, _, names in os.walk(input_dir):
        for f in names:
            if f.lower().endswith('.png'):
                present.add(f[:-4])
    folders_of_pid = collections.defaultdict(set)
    pids_of_folder = collections.defaultdict(set)
    for r in csv.DictReader(open(index_csv)):
        if r['arquivo'] in present and r['PatientID']:
            folders_of_pid[r['PatientID']].add(r['pasta'])
            pids_of_folder[r['pasta']].add(r['PatientID'])

    seen, component_of = set(), {}
    for start in sorted(pids_of_folder):
        if start in seen:
            continue
        stack, component = [start], set()
        while stack:
            folder = stack.pop()
            if folder in seen:
                continue
            seen.add(folder)
            component.add(folder)
            for pid in pids_of_folder.get(folder, ()):
                for other in folders_of_pid.get(pid, ()):
                    if other not in seen:
                        stack.append(other)
        label = '+'.join(sorted(component))
        for folder in component:
            component_of[folder] = label
    return component_of, pids_of_folder


def sex_by_folder(input_dir):
    out = {}
    for sex in os.listdir(input_dir):
        d = os.path.join(input_dir, sex)
        if os.path.isdir(d):
            for subject in os.listdir(d):
                out[subject] = sex
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--index', default=None, help='Phase 0 dicom_index.csv (default: provenance)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    tables = paths.provenance()
    a.index = a.index or str(tables / 'dicom_index.csv')

    component_of, pids_of_folder = individuals(a.index, a.input)
    sex = sex_by_folder(a.input)
    subjects = sorted(sex)

    by_individual = collections.defaultdict(list)
    for s in subjects:
        by_individual[component_of.get(s, s)].append(s)

    two_people = sorted(p for p, v in pids_of_folder.items() if len(v) > 1)
    for folder in two_people:
        print(f'  ! folder {folder} holds {len(pids_of_folder[folder])} PatientIDs')

    multi = {k: v for k, v in by_individual.items() if len(v) > 1}
    print(f'folders={len(subjects)}  individuals={len(by_individual)}')
    for k, v in sorted(multi.items()):
        print(f'  ! individual {k} spans {len(v)} folders: {sorted(v)} -> kept together')

    # Stratify by sex at the level of the individual.
    by_sex = collections.defaultdict(list)
    for ind, folders in by_individual.items():
        s = collections.Counter(sex[f] for f in folders).most_common(1)[0][0]
        by_sex[s].append(ind)

    rng = random.Random(a.seed)
    assignment = {}
    for s, inds in sorted(by_sex.items()):
        inds = sorted(inds)                 # deterministic order before the shuffle
        rng.shuffle(inds)
        n = len(inds)
        n_train = int(RATIOS[0] * n)
        n_val = int(RATIOS[1] * n)
        for i, ind in enumerate(inds):
            assignment[ind] = 'train' if i < n_train else ('val' if i < n_train + n_val else 'test')

    # ---- guarantees, before anything is copied ----
    by_split = collections.defaultdict(set)
    for ind, sp in assignment.items():
        by_split[sp].add(ind)
    for x, y in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        overlap = by_split[x] & by_split[y]
        assert not overlap, f'LEAK: individuals in both {x} and {y}: {overlap}'
    print('ok: no PatientID crosses a split boundary')

    plan = []
    for ind, folders in sorted(by_individual.items()):
        for f in sorted(folders):
            plan.append({'individual': ind, 'folder': f, 'sex': sex[f], 'split': assignment[ind]})
    distribution = collections.Counter((r['split'], r['sex']) for r in plan)
    print('distribution (folders):', dict(sorted(distribution.items())))
    print('distribution (individuals):', dict(collections.Counter(assignment.values())))

    tables.mkdir(parents=True, exist_ok=True)
    with open(tables / 'split_plan.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['individual', 'folder', 'sex', 'split'])
        w.writeheader()
        w.writerows(plan)
    if a.dry_run:
        return

    copied = 0
    for r in plan:
        src = os.path.join(a.input, r['sex'], r['folder'])
        if not os.path.isdir(src):
            continue
        dst = os.path.join(a.output, r['split'], r['sex'], r['folder'])
        shutil.copytree(src, dst, dirs_exist_ok=True)
        copied += sum(len(f) for _, _, f in os.walk(dst))
    print(f'copied {copied} files to {a.output}')

    with open(os.path.join(a.output, '_split_summary.json'), 'w') as fh:
        json.dump({'seed': a.seed, 'ratios': RATIOS,
                   'individuals': len(by_individual), 'folders': len(subjects),
                   'individuals_spanning_folders': {k: sorted(v) for k, v in multi.items()},
                   'distribution': {f'{k[0]}/{k[1]}': v for k, v in sorted(distribution.items())}},
                  fh, indent=2, ensure_ascii=False)


if __name__ == '__main__':
    main()
