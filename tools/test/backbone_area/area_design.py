"""Randomly sample distinct pixel areas, then a legal (H,W) for each area."""
from collections import defaultdict
import random


def sample_shapes(height, width, count, seed):
    by_area = defaultdict(list)
    for h in range(64, height + 1, 32):
        for w in range(64, width + 1, 32):
            by_area[h * w].append((h, w))
    areas = sorted(by_area)
    if not 4 <= count <= len(areas):
        raise ValueError(f"Requested {count} points; need 4..{len(areas)} for {height}x{width}")
    rng = random.Random(f'shapes:{seed}')
    shapes = []
    for i in range(count):
        # Each rank stratum contributes a random area; every area is feasible
        # and different. Orientations with the same area remain eligible.
        start, stop = i * len(areas) // count, (i + 1) * len(areas) // count
        area = areas[rng.randrange(start, stop)]
        h, w = rng.choice(by_area[area])
        shapes.append(dict(h=h, w=w))
    return shapes
