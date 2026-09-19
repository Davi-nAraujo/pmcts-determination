#!/usr/bin/env python3
"""
Phase 2 — DICOM frames to PNGs: the pivot windows, rendered.

Each corpus image is one frame of a VRT radial series that the syngo.via
workstation has already rendered as 8-bit RGB Secondary Capture (see
render_core.py). For every pivot in pivots.csv, the frames of its window are
decoded, rendered and written as

    <output>/<sex>/<subject>/<region>/<frame>.png

Two modes:

  --mode corpus       (default) the path the corpus was built with. Frames are
                      grouped by (SeriesInstanceUID, subject folder) and ordered
                      by file name; each frame gets the 2-98 percentile stretch,
                      CLAHE (2.0, 8x8) and the 1024 px cap, and a frame failing
                      the quality gates is dropped.

  --mode passthrough  an alternative, not used for the corpus. Frames are grouped
                      by SeriesInstanceUID alone and ordered by InstanceNumber;
                      only frames that are themselves
                      VRT enter a group (one series mixes LOCALIZER, MPR THICK and
                      VRT frames under a single SeriesInstanceUID); no stretch and
                      no CLAHE, which change the contrast of an already rendered
                      image.

In both modes the window is circular and always 2X+1 frames when the series has
that many.

The corpus distributed with this study is fixed by manifests/dataset_140.csv and
envs/dataset.sha256; its per-image provenance is in the private package.

    IML_DICOM=<archive> python code/1_data_preprocessing/build_dataset.py --output <dir>
"""
import argparse
import collections
import csv
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import pydicom
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render_core import render, passes  # noqa: E402

from protocol import paths  # noqa: E402


def load_index(path):
    index = list(csv.DictReader(open(path)))
    for r in index:
        try:
            r['_inst'] = int(r['InstanceNumber'])
        except (ValueError, KeyError):
            r['_inst'] = 0
    return index


def frame_groups(index, mode):
    """The frame groups a window is drawn from, and their order.

    corpus      : key (SeriesUID, subject folder), ordered by file name
    passthrough : key (SeriesUID,), ordered by InstanceNumber, VRT frames only
    """
    groups = collections.defaultdict(list)
    for r in index:
        if mode == 'passthrough' and r['is_vrt'] != '1':
            continue                      # filter by FRAME, not by series
        key = (r['SeriesUID'], r['pasta']) if mode == 'corpus' else (r['SeriesUID'],)
        groups[key].append(r)
    for frames in groups.values():
        frames.sort(key=(lambda r: r['arquivo']) if mode == 'corpus' else (lambda r: r['_inst']))
    return groups


def circular_window(n, i, x):
    """Circular window: always exactly 2x+1 indices when n >= 2x+1."""
    return sorted({(i + j) % n for j in range(-x, x + 1)})


LABEL_RE = re.compile(r'(\d{1,4})\s*([MFmf])\b')
SEX_BY_LETTER = {'M': 'Masculino', 'F': 'Feminino'}


def sex_from_label(subject):
    """The letter of the subject label is the source of sex.

    Not the archive folder, which files at least one female subject under
    Masculino/, and not PatientSex, which is 'O' or empty for much of the cohort.
    The label letter never disagrees with PatientSex in the 29,933 files where
    both exist.
    """
    m = LABEL_RE.search(subject)
    return SEX_BY_LETTER.get(m.group(2).upper()) if m else None


def validate_id(subject):
    """Case-level evaluation groups flattened file names on the first '_', so an
    underscore inside a subject ID would split one subject into two cases."""
    if '_' in subject:
        raise ValueError(f"subject ID contains '_': {subject!r} — it would be split into two cases")


ARGS = None


def work(task):
    destination, source = task
    try:
        ds = pydicom.dcmread(source)
        u8 = render(ds, stretch=ARGS.stretch, clahe=ARGS.clahe, max_size=ARGS.max_size,
                    voi_before_rescale=(ARGS.mode == 'passthrough'))
    except Exception as e:
        return destination, f'{type(e).__name__}: {e}', None
    if ARGS.quality_gates and not passes(u8):
        return destination, 'failed the quality gates', None
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    Image.fromarray(u8).save(destination)
    return destination, '', u8.shape


def init(args):
    global ARGS
    ARGS = args


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode', choices=['corpus', 'passthrough'], default='corpus')
    ap.add_argument('--index', default=None, help='Phase 0 dicom_index.csv (default: provenance)')
    ap.add_argument('--pivots', default=None, help='Phase 1 pivots.csv (default: provenance)')
    ap.add_argument('--output', required=True)
    ap.add_argument('--half-window', type=int, default=5, help='X: 2X+1 frames per region')
    ap.add_argument('--max-size', type=int, default=1024, dest='max_size')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    tables = paths.provenance()
    a.index = a.index or str(tables / 'dicom_index.csv')
    a.pivots = a.pivots or str(tables / 'pivots.csv')
    a.stretch = a.clahe = a.quality_gates = (a.mode == 'corpus')

    index = load_index(a.index)
    # 1,667 file names repeat across subjects (3,992 files): a frame is identified
    # by (file, folder), never by its name alone.
    by_file = collections.defaultdict(list)
    for r in index:
        by_file[r['arquivo']].append(r)
    groups = frame_groups(index, a.mode)
    pivots = list(csv.DictReader(open(a.pivots)))

    tasks, plan, problems = [], [], []
    relabelled = set()
    for p in pivots:
        subject, region = p['sujeito'], p['regiao']
        try:
            validate_id(subject)
        except ValueError as e:
            problems.append(str(e))
            continue
        candidates = by_file.get(p['arquivo'], [])
        r = next((c for c in candidates if c['pasta'] == p['pasta_real']), None) or \
            next((c for c in candidates if c['pasta'] == subject), None) or \
            (candidates[0] if candidates else None)
        if r is None:
            problems.append(f'{subject}/{region}: pivot {p["arquivo"]} not in the index')
            continue
        key = (r['SeriesUID'], r['pasta']) if a.mode == 'corpus' else (r['SeriesUID'],)
        group = groups.get(key)
        if not group:
            problems.append(f'{subject}/{region}: pivot is not in a VRT series')
            continue
        names = [x['arquivo'] for x in group]
        if p['arquivo'] not in names:
            problems.append(f'{subject}/{region}: pivot outside its group ({len(group)} frames)')
            continue
        i = names.index(p['arquivo'])
        n = len(group)
        if n < 2 * a.half_window + 1:
            problems.append(f'{subject}/{region}: series of {n} frames < {2 * a.half_window + 1} required')
        window = circular_window(n, i, a.half_window)
        for k in window:
            f = group[k]
            sex = sex_from_label(subject) or f['pasta_sexo']
            if sex != f['pasta_sexo']:
                relabelled.add((subject, f['pasta_sexo'], sex))
            destination = os.path.join(a.output, sex, subject, region, f['arquivo'] + '.png')
            tasks.append((destination, f['path']))
        plan.append({'subject': subject, 'region': region, 'n': len(window),
                     'series': r['SeriesUID'], 'group_size': n})

    for subject, folder, label in sorted(relabelled):
        print(f'  ! sex taken from the label: {subject} is under {folder}/ but its label says {label}')
    print(f'mode={a.mode}  regions={len(plan)}  frames={len(tasks)}  problems={len(problems)}')
    for q in problems[:10]:
        print('   !', q)
    if a.dry_run:
        return

    with ProcessPoolExecutor(max_workers=a.workers, initializer=init, initargs=(a,)) as ex:
        results = list(ex.map(work, tasks, chunksize=20))
    failures = [(d, e) for d, e, _ in results if e]
    print(f'written={len(results) - len(failures)}  errors/dropped={len(failures)}')
    for d, e in failures[:10]:
        print('   !', os.path.relpath(d, a.output), e)

    per_subject = collections.Counter()
    for d, e, _ in results:
        if not e:
            per_subject[os.path.basename(os.path.dirname(os.path.dirname(d)))] += 1
    distribution = collections.Counter(per_subject.values())
    summary = {'mode': a.mode, 'regions': len(plan), 'frames_planned': len(tasks),
               'written': len(results) - len(failures), 'problems': problems,
               'failures': [f'{os.path.relpath(d, a.output)}: {e}' for d, e in failures],
               'pngs_per_subject': dict(sorted(distribution.items())),
               'sex_taken_from_label': sorted(f'{s}: folder={f} label={l}'
                                              for s, f, l in relabelled)}
    os.makedirs(a.output, exist_ok=True)
    with open(os.path.join(a.output, '_build_summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print('PNGs per subject:', dict(sorted(distribution.items())))


if __name__ == '__main__':
    main()
