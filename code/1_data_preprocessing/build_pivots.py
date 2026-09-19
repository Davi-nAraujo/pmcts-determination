#!/usr/bin/env python3
"""
Phase 1 — the canonical pivot table, resolved against the Phase 0 index.

`lista_pivos.txt` (289 lines) is the forensic specialist's manual choice of the
frontal frame (theta = 0) of each region's series — the single human annotation
in the pipeline, which cannot be derived from the data. This resolves every line
against the DICOM index and writes it keyed by SOPInstanceUID, a form that
survives any re-export of the archive.

The frame window around each pivot:
  1. group = (SeriesInstanceUID, subject folder)
  2. order = by file name
  3. window = circular, pivot +/- 5  -> exactly 11 frames

The subject folder is part of the group because a series can be filed partly
under two subject folders of the archive; grouping by SeriesInstanceUID alone
would draw the window across both.

Both inputs and outputs carry PatientID and DICOM UIDs, so they live in the
private package (protocol.paths.provenance()), never in the repository.

Outputs:
  pivots.csv                289 rows, keyed by SOPInstanceUID
  pivot_janelas.csv         every frame of every window
  pivot_reconciliacao.csv   predicted window vs PNGs on disk, per --reconcile tree
  pivot_resumo.json         counts and unresolved lines

    python code/1_data_preprocessing/build_pivots.py [--reconcile $IML_DATA]
"""
import argparse
import collections
import csv
import json
import os
import re
from pathlib import Path

from protocol import paths

HALF_WINDOW = 5
LINE_RE = re.compile(r'(Masculino|Feminino)/([^/]+)/([^/]+)/([^/]+)\.png')


def load_index(tables):
    """(rows by file name, frames by (SeriesUID, folder) sorted by file name)."""
    index = list(csv.DictReader(open(tables / 'dicom_index.csv')))
    by_name = collections.defaultdict(list)
    groups = collections.defaultdict(list)
    for r in index:
        by_name[r['arquivo']].append(r)
        groups[(r['SeriesUID'], r['pasta'])].append(r)
    for frames in groups.values():
        frames.sort(key=lambda r: r['arquivo'])
    return by_name, groups


def pngs_on_disk(trees):
    """(subject, region) -> {tree name: {file stems}}"""
    out = collections.defaultdict(dict)
    for name, base in trees.items():
        for dp, _, names in os.walk(base):
            stems = {os.path.splitext(f)[0] for f in names if f.lower().endswith('.png')}
            if not stems:
                continue
            region = os.path.basename(dp)
            subject = os.path.basename(os.path.dirname(dp))
            out[(subject, region)][name] = stems
    return out


def circular_window(n, i, x=HALF_WINDOW):
    return sorted({(i + j) % n for j in range(-x, x + 1)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pivot-list', type=Path, default=None,
                    help='default: <provenance>/lista_pivos.txt')
    ap.add_argument('--reconcile', type=Path, nargs='*', default=[],
                    help='PNG trees to compare the predicted windows against')
    a = ap.parse_args()

    tables = paths.provenance()
    pivot_list = a.pivot_list or tables / 'lista_pivos.txt'
    trees = {p.name: str(p) for p in a.reconcile if p.is_dir()}

    by_name, groups = load_index(tables)
    on_disk = pngs_on_disk(trees)

    pivots, windows, unresolved = [], [], []
    by_region = collections.defaultdict(set)

    for line_no, line in enumerate(open(pivot_list, encoding='utf-8'), 1):
        line = line.strip().rstrip(',')
        if not line or line.startswith('#'):
            continue
        m = LINE_RE.search(line)
        if not m:
            unresolved.append({'line': line_no, 'text': line, 'reason': 'does not match the pattern'})
            continue
        _, subject, region, stem = m.groups()
        candidates = [r for r in by_name.get(stem, []) if r['pasta'] == subject] or by_name.get(stem, [])
        if not candidates:
            unresolved.append({'line': line_no, 'text': line, 'reason': 'file not in the DICOM index'})
            continue
        r = candidates[0]
        group = groups[(r['SeriesUID'], r['pasta'])]
        names = [x['arquivo'] for x in group]
        i = names.index(stem)
        w = circular_window(len(group), i)
        pivots.append({
            'sujeito': subject, 'regiao': region, 'pasta_sexo': r['pasta_sexo'],
            'pasta_real': r['pasta'],
            'series_uid': r['SeriesUID'], 'sop_uid': r['SOPUID'], 'arquivo': stem,
            'instance_number': r['InstanceNumber'],
            'indice_no_grupo': i, 'tamanho_do_grupo': len(group),
            'n_janela': len(w),
            'PatientID': r['PatientID'], 'nome_hash': r['nome_hash'],
            'StudyDate': r['StudyDate'], 'StudyUID': r['StudyUID'],
            'SeriesDescription': r['SeriesDescription'], 'BodyPart': r['BodyPart'],
            'is_vrt': r['is_vrt'], 'linha_origem': line_no,
        })
        for k in w:
            f = group[k]
            windows.append({
                'sujeito': subject, 'regiao': region, 'arquivo': f['arquivo'],
                'sop_uid': f['SOPUID'], 'series_uid': f['SeriesUID'],
                'instance_number': f['InstanceNumber'], 'pasta_real': f['pasta'],
                'indice_no_grupo': k, 'path': f['path'],
            })
            by_region[(subject, region)].add(f['arquivo'])

    tables.mkdir(parents=True, exist_ok=True)
    with open(tables / 'pivots.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(pivots[0].keys()))
        w.writeheader()
        w.writerows(pivots)
    with open(tables / 'pivot_janelas.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(windows[0].keys()))
        w.writeheader()
        w.writerows(windows)

    # ---- reconciliation against PNG trees on disk ----
    rows, counts = [], collections.Counter()
    for key in sorted(set(by_region) | set(on_disk)):
        subject, region = key
        predicted = by_region.get(key, set())
        row = {'sujeito': subject, 'regiao': region, 'n_previsto': len(predicted)}
        for tree in trees:
            actual = on_disk.get(key, {}).get(tree)
            if actual is None:
                row[f'n_{tree}'] = ''
                row[f'status_{tree}'] = 'ausente'
                continue
            row[f'n_{tree}'] = len(actual)
            if not predicted:
                status = 'sem_pivo'
            elif actual == predicted:
                status = 'exato'
            elif actual < predicted:
                status = 'subconjunto'
            elif predicted < actual:
                status = 'superconjunto'
            else:
                status = 'divergente'
            row[f'status_{tree}'] = status
            counts[f'{tree}:{status}'] += 1
            if status != 'exato':
                row[f'faltando_{tree}'] = '|'.join(sorted(predicted - actual))
                row[f'extra_{tree}'] = '|'.join(sorted(actual - predicted))
        rows.append(row)

    fields = ['sujeito', 'regiao', 'n_previsto']
    for tree in trees:
        fields += [f'n_{tree}', f'status_{tree}', f'faltando_{tree}', f'extra_{tree}']
    if not trees:
        print('no --reconcile tree given: reconciliation skipped')
    with open(tables / 'pivot_reconciliacao.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)

    summary = {
        'lines_read': sum(1 for _ in open(pivot_list, encoding='utf-8')),
        'pivots_resolved': len(pivots), 'unresolved': unresolved,
        'regions_with_window': len(by_region),
        'frames_selected': len(windows),
        'distinct_frames': len({j['arquivo'] for j in windows}),
        'pivots_outside_vrt': [p['sujeito'] + '/' + p['regiao'] for p in pivots if p['is_vrt'] != '1'],
        'windows_shorter_than_11': [f"{p['sujeito']}/{p['regiao']}={p['n_janela']}"
                                    for p in pivots if p['n_janela'] < 2 * HALF_WINDOW + 1],
        'reconciliation': dict(counts),
    }
    with open(tables / 'pivot_resumo.json', 'w') as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
