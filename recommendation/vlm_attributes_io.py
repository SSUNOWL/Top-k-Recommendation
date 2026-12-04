"""Small, dependency-light IO helpers for the catalog-only VLM experiment."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import random
import re
import urllib.error
import urllib.parse
import urllib.request
import warnings
from collections import Counter, defaultdict
from pathlib import Path

try:
    from .vlm_attributes_schema import ATTRIBUTE_NAMES, flatten_record
except ImportError:
    from vlm_attributes_schema import ATTRIBUTE_NAMES, flatten_record

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode('utf-8')


def digest_json(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def atomic_bytes(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(value)
    os.replace(temporary, path)


def write_json(path, value):
    atomic_bytes(path, json_bytes(value))


def file_row(path, base):
    path = Path(path)
    return {'path': path.relative_to(base).as_posix(), 'bytes': path.stat().st_size,
            'sha256': sha256(path)}


def contained_path(base, relative):
    # New manifests use POSIX paths. Never reinterpret arbitrary absolute paths.
    if not isinstance(relative, str) or '\\' in relative:
        raise ValueError('Expected a relative POSIX path')
    rel = Path(relative)
    target = (Path(base) / rel).resolve()
    if rel.is_absolute() or '..' in rel.parts or not target.is_relative_to(Path(base).resolve()):
        raise ValueError('Path escapes declared root: ' + relative)
    return target


def validate_config(config):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', config['run_id']):
        raise ValueError('Invalid run_id')
    if config['arms'] != ['metadata_only', 'image_metadata']:
        raise ValueError('Both prespecified arms are required, in the declared order')
    if not re.fullmatch('[a-f0-9]{40}', config['model']['revision']):
        raise ValueError('Model revision must be a pinned commit')
    if config['sampling']['count'] < len(set(config['sampling']['anchors'])):
        raise ValueError('Sample smaller than anchor set')
    if config['stage'] != 'catalog_attribute_extraction':
        raise ValueError('This runner does not train or evaluate recommendations')
    contained_path(ROOT, config['data']['path'])
    contained_path(ROOT, config['images']['cache_dir'])


def product_stratum(item):
    """Prespecified lexical strata, for QA coverage rather than population estimates."""
    categories = ' / '.join(value for value in (item.get('categories') or [])
                            if value.casefold() not in {'clothing, shoes & jewelry', 'amazon fashion'}).lower()
    text = categories + ' ' + str(item.get('title', '')).lower()
    rules = [('socks', ('socks', 'hosiery')), ('shoes', ('shoes', 'sneaker', 'boot')),
             ('bags', ('handbag', 'tote', 'backpack', 'purse')),
             ('jewelry', ('jewelry', 'earring', 'necklace', 'bracelet')),
             ('dresses', ('dress',)), ('underwear', ('underwear', 'lingerie', 'bra ', 'sleepwear')),
             ('outerwear', ('jacket', 'coat', 'parka', 'hoodie')),
             ('bottoms', ('pants', 'jeans', 'legging', 'shorts', 'skirt')),
             ('tops', ('shirt', 'blouse', 'sweater', 'top ', 'tunics')),
             ('accessories', ('accessories', 'belt', 'wallet', 'sunglasses', 'hat'))]
    # Category words take precedence; title is a fallback for inconsistent hierarchies.
    for haystack in (categories, text):
        for name, words in rules:
            if any(word in haystack for word in words):
                return name
    return 'other'


def select_sample(config, root=ROOT):
    """Select stable IDs in one streaming pass; retain selected metadata in a second."""
    path = contained_path(root, config['data']['path'])
    actual = sha256(path)
    if actual != config['data']['sha256']:
        raise ValueError('Catalog hash differs from the pinned input')
    strata = {}
    with path.open(encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            item_id = item['item_id']
            if item_id in strata:
                raise ValueError('Duplicate item_id in catalog')
            strata[item_id] = product_stratum(item)
    sample_config = config['sampling']
    count = sample_config['count']
    anchors = sample_config['anchors']
    if len(anchors) != len(set(anchors)) or any(i not in strata for i in anchors):
        raise ValueError('Invalid anchor IDs')
    if count > len(strata):
        raise ValueError('Sample exceeds catalog size')
    rng = random.Random(sample_config['seed'])
    groups = defaultdict(list)
    # Preserve the old ascending-ID insertion order of groups and RNG consumption.
    for item_id in sorted(strata):
        if item_id not in anchors:
            groups[strata[item_id]].append(item_id)
    for ids in groups.values():
        rng.shuffle(ids)
    chosen = list(anchors)
    while len(chosen) < count:
        for key in sorted(groups):
            if groups[key] and len(chosen) < count:
                chosen.append(groups[key].pop())
    selected_ids = set(chosen)
    rows = {}
    with path.open(encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            item_id = item['item_id']
            if item_id not in selected_ids:
                continue
            if item_id in rows:
                raise ValueError('Duplicate selected item_id in catalog')
            metadata = {key: item.get(key) for key in
                        ('item_id', 'title', 'categories', 'features', 'description')}
            rows[item_id] = {'item_id': item_id, 'stratum': strata[item_id],
                            'selection': 'anchor' if item_id in anchors else 'stratified',
                            'metadata': metadata, 'image_candidates': item.get('images') or []}
    if set(rows) != selected_ids:
        raise ValueError('Selected catalog items disappeared between passes')
    return [rows[item_id] for item_id in sorted(chosen)]


def _url_ok(url):
    parts = urllib.parse.urlparse(url)
    return (parts.scheme == 'https' and not parts.username and not parts.password
            and parts.hostname in {'m.media-amazon.com', 'images-na.ssl-images-amazon.com',
                                   'images-eu.ssl-images-amazon.com', 'images-fe.ssl-images-amazon.com'})


def inspect_image(path, max_pixels):
    from PIL import Image
    with warnings.catch_warnings():
        warnings.simplefilter('error', Image.DecompressionBombWarning)
        with Image.open(path) as image:
            width, height = image.size
            if width * height > max_pixels or min(width, height) < 16:
                raise ValueError('Image dimensions outside allowed bounds')
            image.verify()
        with Image.open(path) as image:
            image.load()
    return width, height


def download_image(row, config, root=ROOT):
    """Use MAIN first; explicitly record first-image fallback and hi_res->large attempts."""
    images = row['image_candidates']
    if not images:
        return {'status': 'no_images', 'reason': 'catalog_has_no_images', 'attempts': []}
    selected = next((x for x in images if x.get('variant') == 'MAIN'), images[0])
    reason = 'main' if selected.get('variant') == 'MAIN' else 'no_main_first_image'
    settings = config['images']
    attempts = []
    urls = list(dict.fromkeys(selected.get(key) for key in ('hi_res', 'large') if selected.get(key)))
    cache = contained_path(root, settings['cache_dir'])
    cache.mkdir(parents=True, exist_ok=True)
    for url in urls:
        if not _url_ok(url):
            attempts.append({'url': url, 'status': 'unsupported_url'})
            continue
        name = hashlib.sha256(url.encode('utf-8')).hexdigest() + '.image'
        target = cache / name
        stamp = target.with_suffix('.json')
        try:
            if target.exists() and stamp.exists():
                old = read_json(stamp)
                if old['url'] != url or old['sha256'] != sha256(target):
                    raise ValueError('Image cache integrity mismatch; preserve and investigate')
                width, height = inspect_image(target, settings['max_decode_pixels'])
            elif target.exists() or stamp.exists():
                raise ValueError('Incomplete image cache; preserve and investigate')
            else:
                request = urllib.request.Request(url, headers={'User-Agent': 'TP-academic-image-audit/1.0'})
                with urllib.request.urlopen(request, timeout=settings['timeout_seconds']) as response:
                    if not _url_ok(response.geturl()):
                        raise ValueError('Redirect to an unsupported host')
                    content = response.read(settings['max_bytes'] + 1)
                if len(content) > settings['max_bytes']:
                    raise ValueError('Image exceeds byte limit')
                temporary = target.with_suffix('.download')
                temporary.write_bytes(content)
                try:
                    width, height = inspect_image(temporary, settings['max_decode_pixels'])
                    temporary.replace(target)
                except Exception:
                    temporary.unlink(missing_ok=True)
                    raise
                write_json(stamp, {'url': url, 'sha256': sha256(target), 'bytes': target.stat().st_size})
            attempts.append({'url': url, 'status': 'ready'})
            return {'status': 'ready', 'reason': reason, 'selected_variant': selected.get('variant'),
                    'url': url, 'cache_path': target.relative_to(root).as_posix(),
                    'sha256': sha256(target), 'bytes': target.stat().st_size,
                    'width': width, 'height': height, 'attempts': attempts}
        except (OSError, ValueError, urllib.error.URLError) as exc:
            attempts.append({'url': url, 'status': 'download_or_decode_error',
                             'error': type(exc).__name__ + ': ' + str(exc)})
    return {'status': 'download_error', 'reason': reason,
            'selected_variant': selected.get('variant'), 'attempts': attempts}


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def jsonl_bytes(rows):
    return ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in rows).encode('utf-8')


def load_records(out):
    return sorted((read_json(p) for p in (Path(out) / 'records').glob('*.json')),
                  key=lambda row: (row['item_id'], row['arm']))


def csv_bytes(rows, columns):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator='\n', extrasaction='raise')
    writer.writeheader()
    for row in rows:
        # Catalog/model strings are untrusted spreadsheet values. Preserve exact JSON elsewhere.
        writer.writerow({key: ("'" + value if isinstance(value, str) and value.lstrip().startswith(('=', '+', '-', '@')) else value)
                         for key, value in row.items()})
    return stream.getvalue().encode('utf-8-sig')


def expected_tables(sample, records, config):
    by_id = {row['item_id']: row for row in sample}
    columns = ['item_id', 'arm', 'status', 'stratum', 'title', 'parse_error', 'target_identified', 'image_status']
    for name in ATTRIBUTE_NAMES:
        columns += [name + suffix for suffix in ('_values', '_source', '_evidence')]
    columns += ['conflicts_json', 'notes_json']
    features, attributes = [], []
    for record in sorted(records, key=lambda r: (r['item_id'], r['arm'])):
        item = by_id[record['item_id']]
        feature = {key: '' for key in columns}
        feature.update(item_id=record['item_id'], arm=record['arm'], status=record['status'],
                       stratum=item['stratum'], title=item['metadata'].get('title') or '',
                       parse_error=record.get('parse_error') or '')
        if record['status'] == 'ok':
            feature.update(flatten_record(record['parsed']))
        features.append(feature)
        attributes.append({key: record.get(key) for key in ('item_id', 'arm', 'status', 'parsed', 'parse_error', 'metrics')})
    ready = sum(row['image_record']['status'] == 'ready' for row in sample)
    available = sum(row['image_record']['status'] != 'no_images' for row in sample)
    arm_results = {}
    quality = True
    for arm in config['arms']:
        subset = [r for r in records if r['arm'] == arm]
        eligible = len(sample) if arm == 'metadata_only' else ready
        ok = sum(r['status'] == 'ok' for r in subset)
        fraction = ok / eligible if eligible else 0.0
        arm_results[arm] = {'planned': len(sample), 'recorded': len(subset),
                            'eligible': eligible, 'valid': ok,
                            'status_counts': dict(Counter(r['status'] for r in subset)),
                            'schema_valid_fraction': fraction,
                            'ended_without_eos': sum(r.get('metrics', {}).get('ended_with_eos') is False for r in subset),
                            'inference_seconds': sum(r.get('metrics', {}).get('seconds', 0) for r in subset)}
        quality &= fraction >= config['quality']['minimum_schema_fraction']
    image_fraction = ready / available if available else 0.0
    quality &= image_fraction >= config['quality']['minimum_download_fraction']
    summary = {'run_id': config['run_id'], 'stage': config['stage'], 'sample_items': len(sample),
               'planned_records': len(sample) * len(config['arms']), 'recorded': len(records),
               'strata_counts': dict(Counter(row['stratum'] for row in sample)),
               'images': {'available_in_catalog': available, 'ready': ready,
                          'image_download_fraction': image_fraction,
                          'status_counts': dict(Counter(row['image_record']['status'] for row in sample))},
               'arms': arm_results, 'quality_gate_passed': bool(quality),
               'manual_review_pending': True,
               'semantic_accuracy_measured': False, 'recommendation_evaluation': 'not_applicable',
               'scope': 'Stratified QA pilot. Schema validity is not attribute correctness; no Recall@20 is measured.'}
    qa_rows = []
    ordered = sorted(sample, key=lambda row: (row['selection'] != 'anchor', row['item_id']))
    for row in ordered[:config['quality']['manual_review_items']]:
        qa_rows.append({'item_id': row['item_id'], 'stratum': row['stratum'],
                        'title': row['metadata'].get('title') or '',
                        'target_correct': '', 'visual_attributes_correct': '', 'text_copy_only': '',
                        'useful_new_visual_information': '', 'conflict_handling_correct': '', 'reviewer_notes': ''})
    qa_columns = ['item_id', 'stratum', 'title', 'target_correct', 'visual_attributes_correct',
                  'text_copy_only', 'useful_new_visual_information', 'conflict_handling_correct', 'reviewer_notes']
    return {'features.csv': csv_bytes(features, columns), 'attributes.jsonl': jsonl_bytes(attributes),
            'results.json': json_bytes(summary), 'manual_review.csv': csv_bytes(qa_rows, qa_columns)}


def build_tables(out):
    out = Path(out)
    for name, content in expected_tables(read_jsonl(out / 'sample.jsonl'), load_records(out),
                                         read_json(out / 'config_snapshot.json')).items():
        atomic_bytes(out / name, content)
