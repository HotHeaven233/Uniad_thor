#!/usr/bin/env python3
"""Capture all graphs offline, then run the paired online test. Never draws figures."""
import argparse
import subprocess
import sys
from pathlib import Path

from common import read_json, read_status
from design import add_options, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    args = parser.parse_args()
    validate(parser, args)
    run = args.run_dir.resolve()
    scripts = Path(__file__).resolve().parent
    if not run.exists():
        subprocess.run([sys.executable, str(scripts/'offline_capture.py'), *sys.argv[1:]], check=True)
    phase = read_status(run).get('phase')
    if phase not in ('ready', 'testing', 'done'):
        parser.exit(1, f'Run is {phase!r}. Inspect {run}/worker.log. Use a fresh directory for a new run.\n')
    plan = read_json(run/'plan.json')
    settings = {'min_aspect':args.min_aspect, 'max_aspect':args.max_aspect,
                'capture_warmups':args.capture_warmups, 'repeats':args.repeats}
    if args.seed is not None:
        settings['seed'] = args.seed
    if args.shape_seed is not None or args.seed is not None:
        settings['shape_seed'] = args.shape_seed if args.shape_seed is not None else args.seed
    if plan.get('design') != 'thor-graph-aspect-v1' or any(plan.get(k) != v for k,v in settings.items()):
        parser.exit(1, 'Existing plan differs from requested settings. Choose a fresh --run-dir.\n')
    if phase != 'done':
        subprocess.run([sys.executable, str(scripts/'online_test.py'), '--run-dir', str(run)], check=True)
    from measurements import load_measurements
    _, rows = load_measurements(run)
    print(f"Validated {len(rows)} paired shapes. Scene seed {plan['seed']}, shape seed {plan['shape_seed']}.")
    print(run)


if __name__ == '__main__':
    main()
