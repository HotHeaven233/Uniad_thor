"""Random workloads, forward-trace validation and CPU-side data format."""
import csv
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np

GRID = 40000
POINTS = 100
SCENES = 3
PAIR_SEED = 20261130
ROW_BYTES = GRID // 8


def query_counts(seed):
    # One randomly chosen integer per stratum; avoid tiny all-invisible cases.
    rng = random.Random(f"count/{seed}")
    lo = 32
    span = GRID - lo
    return [rng.randrange(lo+i*span//POINTS, lo+(i+1)*span//POINTS)
                  for i in range(POINTS)] + [GRID]


def query_ids(seed, pair_number, q):
    if q == GRID:
        return np.arange(GRID, dtype=np.int64)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed,pair_number,q,1])))
    return np.sort(rng.choice(GRID, size=q, replace=False)).astype(np.int64)


def encode_mask(indices):
    mask = np.zeros(GRID, dtype=np.uint8)
    mask[indices] = 1
    return np.packbits(mask, bitorder='little').tobytes()


def frame_pairs(infos):
    groups = {}
    for i, info in enumerate(infos):
        groups.setdefault(str(info['scene_token']), []).append(i)
    eligible = sorted(scene for scene, ids in groups.items() if len(ids) >= 2)
    if len(eligible) < SCENES:
        raise ValueError(f'Need {SCENES} scenes with two consecutive frames')
    rng = random.Random(PAIR_SEED)
    pairs = []
    for scene in rng.sample(eligible, SCENES):
        ids = sorted(groups[scene], key=lambda i: infos[i]['timestamp'])
        j = rng.randrange(1, len(ids))
        if infos[ids[j-1]]['timestamp'] >= infos[ids[j]]['timestamp']:
            raise ValueError(f'Frames are not chronological: {scene}')
        pairs.append(dict(scene=scene, previous=ids[j-1], measured=ids[j]))
    return pairs


def load_run(path, seed, check_marker=True):
    path = Path(path)
    if check_marker and not (path/'COMPLETE').is_file():
        raise ValueError(f'Incomplete run: {path}')
    manifest = json.loads((path/'manifest.json').read_text())
    counts = query_counts(seed)
    legacy = manifest['version'] == 1 and manifest['counts'] == [0] + counts
    current = manifest['version'] == 2 and manifest['counts'] == counts
    if (not (legacy or current) or manifest['seed'] != seed
            or len(manifest['pairs']) != SCENES):
        raise ValueError(f'Inconsistent run manifest: {path}')
    expected = {(p['scene'], q) for p in manifest['pairs'] for q in counts}
    if len(expected) != SCENES*len(counts):
        raise ValueError('Repeated scene in manifest')
    seen = set()
    rows = []
    offsets = set()
    with (path/'frames.csv').open(newline='') as f, (path/'masks.bin').open('rb') as masks:
        for r in csv.DictReader(f):
            if legacy and r['requested_queries'] == '0':
                continue
            q = int(r['actual_queries'])
            key = (r['scene'], q)
            layers = [q]*6
            if (key in seen or key not in expected or int(r['requested_queries']) != q
                    or any(json.loads(r[k]) != layers for k in ('tsa_counts','sca_counts','ffn_counts'))):
                raise ValueError(f'Invalid forward trace: {key}')
            if any(not (math.isfinite(float(r[k])) and float(r[k]) > 0)
                   for k in ('encoder_core_ms','encoder_wrapper_ms','e2e_wall_ms')):
                raise ValueError(f'Invalid timing: {key}')
            offset = int(r['mask_offset'])
            if legacy:
                # Legacy files may interleave zero masks. Only access positive-query blocks.
                if offset < 0 or offset % ROW_BYTES or offset in offsets:
                    raise ValueError('Invalid legacy mask offset')
                masks.seek(offset)
                offsets.add(offset)
            elif offset != masks.tell():
                raise ValueError('Mask offset mismatch')
            bits = masks.read(ROW_BYTES)
            if (len(bits) != ROW_BYTES or hashlib.sha256(bits).hexdigest() != r['mask_sha256']
                    or int(np.unpackbits(np.frombuffer(bits,np.uint8)).sum()) != q):
                raise ValueError(f'Invalid active mask: {key}')
            seen.add(key)
            rows.append(r)
        if seen != expected or (not legacy and masks.read(1)):
            raise ValueError('Missing frames or unmatched mask data')
    return rows
