"""Reuse the random-query benchmark's seeded IDs, scene sampling and real model call."""
import random
import subprocess
import time
import numpy as np
from pathlib import Path
import profile_encoder_model_a_thor as base

ROOT = Path(__file__).resolve().parents[3]
GRID = 40000
SCENES = 3
PAIR_SEED = 20261130


def query_ids(seed, pair_number, q):
    if q == GRID:
        return np.arange(GRID, dtype=np.int64)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed,pair_number,q,1])))
    return np.sort(rng.choice(GRID, size=q, replace=False)).astype(np.int64)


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


def git_head():
    p = subprocess.run(['git','-C',str(ROOT),'rev-parse','HEAD'], capture_output=True,text=True)
    return p.stdout.strip() or 'unavailable'


def forward(model, ds, idx, scene, data_seed, state):
    base.seed_everything(data_seed)
    data = base.collate([ds[idx]], samples_per_gpu=1)
    meta = base._get_first_meta(data)
    if str(meta.get('scene_token', '')) != scene:
        raise RuntimeError(f'Wrong scene at dataset index {idx}')
    state['record'] = None
    base.torch.cuda.synchronize()
    start = time.perf_counter()
    with base.torch.no_grad():
        result = model(return_loss=False, rescale=True, **data)
    base.torch.cuda.synchronize()
    elapsed = (time.perf_counter()-start)*1000
    del result
    if state['record'] is None:
        raise RuntimeError('Encoder was not reached through the full model forward')
    return elapsed, str(meta.get('sample_idx', idx))


