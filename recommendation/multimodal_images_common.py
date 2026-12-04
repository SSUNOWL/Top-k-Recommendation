"""Run-local atomic state and compact return archives for resumable image experiments."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import time

from multimodal_n0_data_v2 import read, require, sha


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def atomic_npz(path, **arrays):
    import numpy as np
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as f: np.savez(f, **arrays)
    os.replace(tmp, path)


def atomic_torch(path, value):
    import torch
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp'); torch.save(value, tmp); os.replace(tmp, path)


def file_record(path, base):
    return {'path': path.relative_to(base).as_posix(), 'bytes': path.stat().st_size, 'sha256': sha(path)}


def verify_record(base, row):
    path = (base / row['path']).resolve()
    require(path.is_relative_to(base.resolve()), 'Manifest path escapes run')
    require(path.is_file() and path.stat().st_size == row['bytes'] and sha(path) == row['sha256'],
            'Changed or missing artifact: ' + str(path))
    return path


def marker(folder, filename='complete.json'):
    files = [file_record(p, folder) for p in sorted(folder.rglob('*'))
             if p.is_file() and p.name != filename and not p.name.endswith('.tmp')]
    atomic_json(folder / filename, {'files': files})


def verify_marker(folder, filename='complete.json'):
    for row in read(folder / filename)['files']: verify_record(folder, row)


def export_attempt(root, out, attempt):
    """Immutable export per attempt. Do not export raw images, token caches or checkpoints."""
    name = f'{out.name}_attempt{attempt:02d}'
    export = root / 'exports' / name / 'analysis'
    export.mkdir(parents=True, exist_ok=False)
    shutil.copytree(out / 'analysis', export, dirs_exist_ok=True)
    records = [file_record(p, out) for p in sorted(out.rglob('*'))
               if p.is_file() and not p.name.endswith('.tmp') and
               ('cache' not in p.relative_to(out).parts and p.name != '.lock')]
    cache_manifest = out / 'cache/visual/complete.json'
    atomic_json(export / 'lab_artifacts.json', {'run_path': str(out), 'files': records,
        'visual_cache_manifest': read(cache_manifest) if cache_manifest.exists() else None,
        'omitted': ['cache/', 'checkpoints/', 'shared raw image cache']})
    marker(export, 'artifact_manifest.json')
    archive = root.parent / f'return_{name}_analysis.tar.gz'
    with tarfile.open(archive, 'x:gz') as tar: tar.add(export, arcname=name)
    Path(str(archive) + '.sha256').write_text(f'{sha(archive)}  {archive.name}\n', encoding='utf-8')
    return {'archive': str(archive), 'bytes': archive.stat().st_size, 'sha256': sha(archive)}
