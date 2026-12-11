#!/usr/bin/env python3
"""Capture exact-shape graphs and leave their owning process ready for online testing."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from common import ROOT, read_status, write_json


def worker(args):
    run=args.run_dir
    def status(phase,**extra):
        write_json(run/'status.json',dict(phase=phase,pid=os.getpid(),**extra))
    with (run/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            status('capturing')
            from runtime import Experiment
            ex=Experiment(args)
            ex.prepare()
            status('ready')
            until=time.monotonic()+args.idle_minutes*60
            while not (run/'START').is_file():
                if (run/'STOP').is_file() or time.monotonic()>=until:
                    status('stopped',message='Idle worker released; use a fresh capture directory to test.')
                    return
                time.sleep(.25)
            status('testing')
            ex.online()
            status('done')
        except BaseException as exc:
            traceback.print_exc()
            status('failed',message=str(exc))
            raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--seed',type=int,default=3260233994)
    p.add_argument('--baseline',help='Existing raw Backbone run or seed directory containing data_source.txt')
    p.add_argument('--small-max-px',type=int,help='Default: historical fitted knee, or 25%% of image area if unavailable')
    p.add_argument('--small-shapes',type=int,default=12)
    p.add_argument('--large-shapes',type=int,default=4)
    p.add_argument('--all-shapes',action='store_true')
    p.add_argument('--repeats',type=int,default=2)
    p.add_argument('--capture-warmups',type=int,default=3)
    p.add_argument('--idle-minutes',type=float,default=60)
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if (not 0<=a.seed<2**32 or a.small_shapes<1 or a.large_shapes<0 or a.repeats<1
            or a.capture_warmups<1 or a.idle_minutes<=0 or (a.small_max_px is not None and a.small_max_px<=0)):
        p.error('Invalid limits, repeat count or seed')
    a.run_dir=a.run_dir.resolve()
    if a.worker:
        return worker(a)
    if a.baseline:
        # Resolve before switching the child process to the checkout.
        a.baseline=str(Path(a.baseline).resolve())
    run=a.run_dir
    run.mkdir(parents=True,exist_ok=False)
    cmd=[sys.executable,'-u',str(Path(__file__).resolve()),*sys.argv[1:],'--run-dir',str(run),'--worker']
    if a.baseline:
        cmd.extend(['--baseline',a.baseline])
    with (run/'worker.log').open('x') as log:
        child=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,
                               stderr=subprocess.STDOUT,start_new_session=True)
    print(f'Capturing (PID {child.pid}). Log: {run}/worker.log',flush=True)
    while True:
        state=read_status(run)
        if state.get('phase')=='ready':
            print(f'READY: {run} (online start window: {a.idle_minutes:g} min)',flush=True)
            return
        if state.get('phase') in ('failed','stopped') or child.poll() is not None:
            raise SystemExit(f"Capture did not reach READY: {state}. See {run}/worker.log")
        time.sleep(.5)


if __name__=='__main__':
    main()
