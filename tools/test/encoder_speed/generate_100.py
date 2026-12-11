#!/usr/bin/env python3
"""Collect or reuse one seeded 100-point paired encoder experiment."""
import argparse
from pathlib import Path
import subprocess
import sys
from scatter_design import positive_counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--optimized', choices=list('BCDW'), default='B')
    p.add_argument('--scenes', type=int, choices=[1,2,3], default=3)
    p.add_argument('--repeats', type=int, default=2)
    args = p.parse_args()
    if not 0 <= args.seed < 2**32 or args.repeats < 1:
        p.error('Use a 32-bit unsigned seed and at least one repeat')
    counts = positive_counts(args.seed)
    script = Path(__file__).with_name('generate_data.py')
    subprocess.run([sys.executable, '-u', str(script), '--seed', str(args.seed),
                    '--run-dir', str(args.run_dir.resolve()), '--scenes', str(args.scenes),
                    '--repeats', str(args.repeats), '--variants', 'A', args.optimized,
                    '--queries', *map(str, counts)], check=True)


if __name__=='__main__':
    main()
