#!/usr/bin/env python3
"""
Phase 0 — a complete index of the files and series in the DICOM archive.

Header reads only (stop_before_pixels=True). Writes only to the provenance
directory (protocol.paths.provenance(), private: the tables carry PatientID).

Why an index first: the 8-digit subfolders of the archive are NOT series — they
are export blocks of 500 files. One series can span two blocks, and one block can
hold two series. Any per-series logic therefore groups by SeriesInstanceUID and
orders by InstanceNumber, never by folder.

Outputs:
  dicom_index.csv     one row per file
  series_index.csv    one row per SeriesInstanceUID
  series_summary.json counts and ordering anomalies

    IML_DICOM=<archive> python code/1_data_preprocessing/index_dicom.py
"""
import collections
import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor

import pydicom

from protocol import paths

SC_SOPCLASS = '1.2.840.10008.5.1.4.1.1.7'   # Secondary Capture Image Storage

# Column names are the schema of the frozen tables in the private package
# (Portuguese, like the corpus labels): pasta_sexo = sex folder, pasta = subject
# folder, arquivo = file name, erro = read error, nome_hash = hash of PatientName.
FIELDS = ['path', 'rel', 'pasta_sexo', 'pasta', 'chunk', 'arquivo', 'erro',
          'SOPUID', 'SeriesUID', 'StudyUID', 'InstanceNumber', 'SeriesNumber',
          'SOPClassUID', 'ImageType', 'Photometric', 'SamplesPerPixel', 'BitsStored',
          'Rows', 'Columns', 'SeriesDescription', 'BodyPart', 'StudyDate',
          'PatientID', 'nome_hash', 'PatientSex', 'is_vrt']

ARCHIVE = None


def read_header(path):
    rel = path[len(ARCHIVE) + 1:]
    parts = rel.split('/')
    base = {'path': path, 'rel': rel,
            'pasta_sexo': parts[0],
            'pasta': parts[1] if len(parts) > 1 else '',
            'chunk': '/'.join(parts[2:-1]),
            'arquivo': parts[-1]}
    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True, force=True)
    except Exception as e:
        base['erro'] = type(e).__name__
        return base
    g = lambda k: str(ds.get(k, '') or '').strip()
    itype = [str(t).upper() for t in (ds.get('ImageType', []) or [])]
    sop_class = g('SOPClassUID')
    base.update({
        'erro': '',
        'SOPUID': g('SOPInstanceUID'), 'SeriesUID': g('SeriesInstanceUID'),
        'StudyUID': g('StudyInstanceUID'),
        'InstanceNumber': g('InstanceNumber'), 'SeriesNumber': g('SeriesNumber'),
        'SOPClassUID': sop_class, 'ImageType': '\\'.join(itype),
        'Photometric': g('PhotometricInterpretation'),
        'SamplesPerPixel': g('SamplesPerPixel'), 'BitsStored': g('BitsStored'),
        'Rows': g('Rows'), 'Columns': g('Columns'),
        'SeriesDescription': g('SeriesDescription'),
        'BodyPart': g('BodyPartExamined').upper(), 'StudyDate': g('StudyDate'),
        'PatientID': g('PatientID'),
        # A short hash, so two records of one person can be matched without the name.
        'nome_hash': hashlib.sha1(g('PatientName').encode('utf-8', 'ignore')).hexdigest()[:8],
        'PatientSex': g('PatientSex').upper(),
        # The frames that feed the corpus: Secondary Capture with VRT in ImageType.
        'is_vrt': int(sop_class == SC_SOPCLASS and 'VRT' in itype),
    })
    return base


def init(archive):
    global ARCHIVE
    ARCHIVE = archive


def main():
    archive = str(paths.dicom())
    out = paths.provenance()
    files = [os.path.join(dp, f) for dp, _, names in os.walk(archive) for f in names]
    print(f'reading {len(files)} files...', flush=True)
    with ProcessPoolExecutor(max_workers=8, initializer=init, initargs=(archive,)) as ex:
        rows = list(ex.map(read_header, files, chunksize=200))

    errors = [r for r in rows if r.get('erro')]
    ok = [r for r in rows if not r.get('erro')]
    print(f'  ok={len(ok)} errors={len(errors)}')

    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'dicom_index.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction='ignore')
        w.writeheader()
        for r in sorted(ok, key=lambda r: r['rel']):
            w.writerow(r)

    # ---- the true grouping: by SeriesInstanceUID ----
    by_series = collections.defaultdict(list)
    for r in ok:
        by_series[r['SeriesUID']].append(r)

    series_rows, bad_order, multi_chunk = [], [], 0
    chunk_series = collections.defaultdict(set)
    for r in ok:
        chunk_series[(r['pasta_sexo'], r['pasta'], r['chunk'])].add(r['SeriesUID'])

    for uid, rs in by_series.items():
        chunks = sorted({r['chunk'] for r in rs})
        folders = sorted({r['pasta'] for r in rs})
        instances = []
        for r in rs:
            try:
                instances.append(int(r['InstanceNumber']))
            except ValueError:
                instances.append(-1)
        # file-name order vs InstanceNumber order
        by_name = [i for _, i in sorted(zip([r['arquivo'] for r in rs], instances))]
        agrees = int(by_name == sorted(instances))
        valid = [i for i in instances if i >= 0]
        contiguous = int(bool(valid) and
                         sorted(valid) == list(range(min(valid), min(valid) + len(valid))))
        if len(chunks) > 1:
            multi_chunk += 1
        if not agrees:
            bad_order.append({'SeriesUID': uid, 'pasta': folders, 'n': len(rs)})
        r0 = rs[0]
        series_rows.append({
            'SeriesUID': uid, 'StudyUID': r0['StudyUID'],
            'pasta_sexo': r0['pasta_sexo'], 'pastas': '|'.join(folders),
            'chunks': '|'.join(chunks), 'n_chunks': len(chunks),
            'n_frames': len(rs),
            'instance_min': min(valid) if valid else '',
            'instance_max': max(valid) if valid else '',
            'contiguo': contiguous, 'ordem_nome_ok': agrees,
            'SeriesNumber': r0['SeriesNumber'],
            'SeriesDescription': r0['SeriesDescription'],
            'BodyPart': r0['BodyPart'], 'Photometric': r0['Photometric'],
            'Rows': r0['Rows'], 'Columns': r0['Columns'],
            'ImageType': r0['ImageType'], 'is_vrt': r0['is_vrt'],
            'PatientID': r0['PatientID'], 'nome_hash': r0['nome_hash'],
            'StudyDate': r0['StudyDate'],
        })

    series_rows.sort(key=lambda d: (d['pasta_sexo'], d['pastas'], d['SeriesNumber']))
    with open(out / 'series_index.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(series_rows[0].keys()))
        w.writeheader()
        w.writerows(series_rows)

    multi_series_chunks = {'/'.join(k): sorted(v) for k, v in chunk_series.items() if len(v) > 1}
    summary = {
        'files_read': len(files), 'ok': len(ok), 'errors': len(errors),
        'n_series': len(by_series),
        'n_series_vrt': sum(1 for s in series_rows if s['is_vrt']),
        'series_across_chunks': multi_chunk,
        'chunks_with_several_series': len(multi_series_chunks),
        'series_name_order_differs': len(bad_order),
        'detail_name_order_differs': bad_order[:20],
        'examples_multi_series_chunk': dict(list(multi_series_chunks.items())[:10]),
    }
    with open(out / 'series_summary.json', 'w') as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print(json.dumps({k: v for k, v in summary.items()
                      if not k.startswith(('detail', 'examples'))}, indent=2))


if __name__ == '__main__':
    main()
