"""Fixed query sets; ordering affects execution only."""
import hashlib
import numpy as np

ARMS = ('row6', 'row1', 'shuffle6', 'shuffle1', 'tile6', 'tile1')


def input_ids(canonical, arm, seed, scene_number, frame_index):
    if not arm.startswith('shuffle'):
        return canonical
    rng = np.random.default_rng(np.random.SeedSequence([seed,scene_number,frame_index,len(canonical),27]))
    return rng.permutation(canonical)


def expected_order(raw, arm, tile, width=200):
    if arm.startswith('tile'):
        y, x = np.divmod(raw, width)
        block = (y // tile) * ((width+tile-1)//tile) + x // tile
        return raw[np.lexsort((raw,block))]
    return raw


def digest(ids):
    return hashlib.sha256(np.asarray(ids,dtype='<i8').tobytes()).hexdigest()
