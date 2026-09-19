#!/usr/bin/env python3
"""Tests for the preprocessing chain. Run directly, no pytest:

    python code/1_data_preprocessing/test_pipeline.py

Tests that need a table from the private package (protocol.paths.provenance())
or a rendered tree ($IML_RENDERED, the output of build_dataset.py --mode corpus)
are skipped, and say so, when it is absent.
"""
import collections
import csv
import os
import random
import sys
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from protocol import paths  # noqa: E402

TESTS = []


def test(f):
    TESTS.append(f)
    return f


def table(name):
    path = paths.provenance() / name
    return path if path.exists() else None


# ---------------- circular window ----------------
@test
def test_window_interior():
    from build_dataset import circular_window
    assert circular_window(73, 30, 5) == list(range(25, 36))


@test
def test_window_wraps_at_the_edges():
    """A window at the start or end of the turntable wraps round; clamping it
    would silently produce regions with fewer than 11 frames."""
    from build_dataset import circular_window
    for i in (0, 72):
        w = circular_window(73, i, 5)
        assert len(w) == 11, f'index {i} gave {len(w)} frames, expected 11'
    assert circular_window(73, 0, 5) == [0, 1, 2, 3, 4, 5, 68, 69, 70, 71, 72]


@test
def test_short_series_does_not_duplicate():
    from build_dataset import circular_window
    w = circular_window(8, 3, 5)
    assert len(w) == 8 and len(set(w)) == 8, 'a short series must return unique indices'


# ---------------- the underscore rule ----------------
@test
def test_validate_id_rejects_underscore():
    from build_dataset import validate_id
    validate_id('51M')
    try:
        validate_id('51_M')
    except ValueError:
        return
    raise AssertionError("validate_id accepted '_' — case grouping would split the subject")


@test
def test_no_corpus_subject_has_underscore():
    """Case-level evaluation groups file names on the first '_'."""
    root = paths.data()
    bad = [s.name for split in ('train', 'val', 'test') if (root / split).is_dir()
           for sex in (root / split).iterdir() if sex.is_dir()
           for s in sex.iterdir() if '_' in s.name]
    assert not bad, f'subjects with an underscore: {bad}'


# ---------------- pivots ----------------
@test
def test_pivots_resolve_and_are_vrt():
    path = table('pivots.csv')
    if not path:
        return 'skipped (pivots.csv not in the provenance directory)'
    pivots = list(csv.DictReader(open(path)))
    assert len(pivots) == 289, f'expected 289 pivots, got {len(pivots)}'
    outside = [p for p in pivots if p['is_vrt'] != '1']
    assert not outside, f'pivots outside a VRT series: {outside[:3]}'


@test
def test_pivot_round_trip_by_sop_uid():
    """The pivot table must survive any re-export: its key is the SOPInstanceUID."""
    index_path, pivots_path = table('dicom_index.csv'), table('pivots.csv')
    if not (index_path and pivots_path):
        return 'skipped (dicom_index.csv or pivots.csv absent)'
    index = {r['SOPUID']: r for r in csv.DictReader(open(index_path))}
    pivots = list(csv.DictReader(open(pivots_path)))
    for p in random.Random(0).sample(pivots, 40):
        r = index.get(p['sop_uid'])
        assert r is not None, f'SOPUID {p["sop_uid"]} not found'
        assert r['arquivo'] == p['arquivo']
        assert r['SeriesUID'] == p['series_uid']


# ---------------- structure of the archive ----------------
@test
def test_export_blocks_are_not_series():
    """The 8-digit subfolders are export blocks of 500 files, not series."""
    index_path = table('dicom_index.csv')
    if not index_path:
        return 'skipped (dicom_index.csv absent)'
    by_series = collections.defaultdict(set)
    by_block = collections.defaultdict(set)
    for r in csv.DictReader(open(index_path)):
        by_series[r['SeriesUID']].add((r['pasta'], r['chunk']))
        by_block[(r['pasta'], r['chunk'])].add(r['SeriesUID'])
    assert any(len(v) > 1 for v in by_series.values()), 'expected a series spread over several blocks'
    assert any(len(v) > 1 for v in by_block.values()), 'expected a block holding several series'


@test
def test_vrt_is_per_frame_not_per_series():
    """At least one series mixes LOCALIZER, MPR THICK and VRT frames under one UID."""
    index_path = table('dicom_index.csv')
    if not index_path:
        return 'skipped (dicom_index.csv absent)'
    flags = collections.defaultdict(set)
    for r in csv.DictReader(open(index_path)):
        flags[r['SeriesUID']].add(r['is_vrt'])
    assert any(v == {'0', '1'} for v in flags.values()), \
        'expected at least one series with both VRT and non-VRT frames'


# ---------------- the corpus pixel path ----------------
@test
def test_corpus_mode_reproduces_the_corpus():
    """Pixels rendered by build_dataset.py --mode corpus equal the corpus pixels."""
    from PIL import Image
    rendered = os.environ.get('IML_RENDERED', '')
    if not rendered or not os.path.isdir(rendered):
        return 'skipped (needs IML_RENDERED: a build_dataset.py --mode corpus output)'
    corpus = {}
    for dp, _, names in os.walk(paths.data()):
        for f in names:
            if f.endswith('.png'):
                corpus[f] = os.path.join(dp, f)
    mine = [os.path.join(dp, f) for dp, _, names in os.walk(rendered) for f in names if f.endswith('.png')]
    compared = 0
    for m in random.Random(7).sample(mine, min(60, len(mine))):
        q = corpus.get(os.path.basename(m))
        if not q:
            continue
        a = np.asarray(Image.open(m).convert('RGB'))
        b = np.asarray(Image.open(q).convert('RGB'))
        assert a.shape == b.shape and np.array_equal(a, b), f'differs: {os.path.basename(m)}'
        compared += 1
    assert compared >= 50, f'only {compared} effective comparisons'


# ---------------- split ----------------
@test
def test_split_keeps_each_individual_on_one_side():
    path = table('split_plan.csv')
    if not path:
        return 'skipped (split_plan.csv absent)'
    splits = collections.defaultdict(set)
    for r in csv.DictReader(open(path)):
        splits[r['individual']].add(r['split'])
    bad = {k: v for k, v in splits.items() if len(v) > 1}
    assert not bad, f'individuals in more than one split: {bad}'


def main():
    passed = failed = 0
    for t in TESTS:
        try:
            result = t()
            print(f'  ok    {t.__name__}' + (f'  [{result}]' if isinstance(result, str) else ''))
            passed += 1
        except Exception as e:
            print(f'  FAIL  {t.__name__}: {e}')
            traceback.print_exc()
            failed += 1
    print(f'\n{passed} passed, {failed} failed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
