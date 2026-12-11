#!/usr/bin/env python3
"""Run a single seeded experiment, a fresh ten-seed batch, or plot recorded data."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT/'tools/test/encoder_random_query'
OUT = ROOT/'work_dirs'
BATCHES = OUT/'Thor_Encoder_batches'
sys.path.insert(0,str(SCRIPTS))


def new_batch():
    BATCHES.mkdir(parents=True,exist_ok=True)
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    folder = Path(tempfile.mkdtemp(prefix=stamp+'_',dir=BATCHES))
    seeds = random.SystemRandom().sample(range(2**32),10)
    (folder/'seeds.json').write_text(json.dumps(seeds,indent=2)+'\n')
    # Pointer is published only after the full batch plan has been written.
    with tempfile.NamedTemporaryFile(mode='w',dir=BATCHES,delete=False) as f:
        f.write(folder.name+'\n')
    os.replace(f.name,BATCHES/'latest.txt')
    return folder,seeds


def read_batch(batch):
    if batch is None:
        pointer=BATCHES/'latest.txt'
        if not pointer.is_file():
            raise SystemExit('No recorded ten-seed batch. Run data first or use plot --seed N.')
        batch=BATCHES/pointer.read_text().strip()
    batch=Path(batch).resolve()
    if not (batch/'seeds.json').is_file():
        raise SystemExit(f'Missing batch manifest: {batch}/seeds.json')
    seeds=json.loads((batch/'seeds.json').read_text())
    if len(seeds)!=10 or len(set(seeds))!=10 or any(type(s) is not int or not 0<=s<2**32 for s in seeds):
        raise SystemExit(f'Invalid batch manifest: {batch}')
    return batch,seeds


def ensure_data(seed, allow_collect):
    from design import load_run
    path = OUT/f'Thor_Encoder_{seed}'
    if path.exists():
        load_run(path,seed)
        print(f'Reusing complete data: {path}',flush=True)
        return path
    if not allow_collect:
        raise SystemExit(f'No complete data for seed {seed}. Plot mode did not start inference.')
    # Keep failed attempts and their logs for diagnosis; only publish complete runs.
    work=Path(tempfile.mkdtemp(prefix=f'partial_Thor_Encoder_{seed}_',dir=OUT))
    print(f'Collecting seed {seed}; raw data and worker.log: {work}',flush=True)
    cmd=[sys.executable,'-u',str(SCRIPTS/'collect.py'),'--seed',str(seed),'--out',str(work)]
    with (work/'worker.log').open('w') as log, subprocess.Popen(
            cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as proc:
        for line in proc.stdout:
            print(line,end='',flush=True)
            log.write(line);log.flush()
        if proc.wait():
            raise SystemExit(f'Collection failed; see {work}/worker.log')
    load_run(work,seed)
    work.rename(path)
    return path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('data','plot','auto'),nargs='?',default='auto')
    which=p.add_mutually_exclusive_group()
    which.add_argument('--seed',type=int,help='one experiment with this unsigned 32-bit seed')
    which.add_argument('--batch',type=Path,help='reopen a saved ten-seed batch directory')
    args=p.parse_args()
    if args.seed is not None and not 0<=args.seed<2**32:
        p.error('seed must be between 0 and 4294967295')
    if args.seed is not None:
        folder,seeds=None,[args.seed]
    elif args.batch or args.mode=='plot':
        folder,seeds=read_batch(args.batch)
    else:
        folder,seeds=new_batch()
    OUT.mkdir(parents=True,exist_ok=True)
    if folder:
        print(f'Batch: {folder}\nSeeds: {seeds}',flush=True)
    results=[]
    for seed in seeds:
        with (OUT/f'.Thor_Encoder_{seed}.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            path=ensure_data(seed,args.mode!='plot')
            if args.mode!='data':
                from plot_result import fit_and_plot
                results.append(fit_and_plot(path,seed))
    if folder and results:
        from plot_result import plot_batch
        plot_batch(folder,results)


if __name__=='__main__':
    main()
