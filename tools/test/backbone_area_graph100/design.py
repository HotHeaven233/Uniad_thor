"""Sampling and CLI settings shared by collection and offline capture."""
import argparse
import math
import random
import secrets
from collections import defaultdict
from pathlib import Path

COUNT = 100


def uint32(value):
    seed = int(value)
    if not 0 <= seed < 2**32:
        raise argparse.ArgumentTypeError('seed must be in [0, 2**32 - 1]')
    return seed


def add_options(parser):
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--seed', type=uint32, help='Scene and default shape seed (default: new random seed)')
    parser.add_argument('--shape-seed', type=uint32, help='Override only the shape seed')
    parser.add_argument('--min-aspect', type=float, default=0.5, help='Minimum W/H, inclusive')
    parser.add_argument('--max-aspect', type=float, default=2.0, help='Maximum W/H, inclusive')
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--capture-warmups', type=int, default=3)


def validate(parser, args):
    if not (math.isfinite(args.max_aspect) and 0 < args.min_aspect <= args.max_aspect):
        parser.error('Expected 0 < min-aspect <= max-aspect < infinity')
    if min(args.repeats, args.capture_warmups) < 1:
        parser.error('Repeat and warmup counts must be positive')


def choose_seeds(args):
    if args.seed is None:
        args.seed = secrets.randbits(32)
    if args.shape_seed is None:
        args.shape_seed = args.seed


def sample(height, width, seed, min_aspect, max_aspect):
    by_area = defaultdict(list)
    for h in range(64, height + 1, 32):
        for w in range(64, width + 1, 32):
            if min_aspect <= w / h <= max_aspect:
                by_area[h * w].append((h, w))
    areas = sorted(by_area)
    if len(areas) < COUNT:
        raise ValueError(f'Only {len(areas)} distinct feasible areas for {height}x{width} '
                         f'and W/H in [{min_aspect}, {max_aspect}]; need {COUNT}.')
    rng = random.Random(f'thor-graph-aspect-v1/{seed}')
    shapes = []
    for i in range(COUNT):
        # Stratify over the ranks of legal areas, then sample a legal orientation.
        start = i * len(areas) // COUNT
        stop = (i + 1) * len(areas) // COUNT
        area = areas[rng.randrange(start, stop)]
        shapes.append(rng.choice(by_area[area]))
    return shapes
