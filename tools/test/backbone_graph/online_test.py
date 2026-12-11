#!/usr/bin/env python3
"""Start or reconnect to the paired online test in the pre-captured worker."""
import argparse
from pathlib import Path
import time
from common import alive, read_status

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--stop',action='store_true',help='Release a ready worker without running the online test')
    a=p.parse_args()
    run=a.run_dir.resolve()
    state=read_status(run)
    phase=state.get('phase')
    if phase=='done':
        print(f'Already complete: {run}')
        return
    if phase not in ('ready','testing') or not alive(run):
        raise SystemExit(f'No live ready worker: {state}. Check the offline log in {run}.')
    if a.stop and phase!='ready':
        p.error('--stop is available while the worker is ready')
    (run/('STOP' if a.stop else 'START')).touch()
    print(f"{'Releasing worker' if a.stop else 'Paired online test'}; follow {run}/worker.log",flush=True)
    while True:
        state=read_status(run)
        phase=state['phase']
        if phase=='done' or (a.stop and phase=='stopped'):
            print(f'{phase.upper()}: {run}')
            return
        if phase in ('stopped','failed') or not alive(run):
            # The worker may have published DONE immediately before releasing its lock.
            if read_status(run).get('phase')=='done':
                return
            raise SystemExit(f'Worker exited: {read_status(run)}. See {run}/worker.log')
        time.sleep(.5)

if __name__=='__main__':
    main()
