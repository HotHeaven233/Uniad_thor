"""CPU-only helpers shared by the three phase entry points."""
import csv
import fcntl
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def write_json(path, value):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(tmp,path)


def read_json(path):
    return json.loads(path.read_text())


def read_status(run):
    return read_json(run/'status.json') if (run/'status.json').exists() else {}


def alive(run):
    with (run/'worker.lock').open('a') as f:
        try:
            fcntl.flock(f,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def history(seed, explicit):
    if explicit:
        d = Path(explicit).resolve()
        if not (d/'raw.csv').is_file() and (d/'data_source.txt').is_file():
            d = Path((d/'data_source.txt').read_text().strip())
        candidates = [d]
    else:
        work = ROOT/'work_dirs'
        d = work/f'Thor_Backbone_{seed}'
        candidates = []
        if (d/'data_source.txt').is_file():
            candidates.append(Path((d/'data_source.txt').read_text().strip()))
        candidates.extend([d,d/'data'])
        old = work/'backbone_area_all'
        candidates.extend(sorted(d.glob('measurements_*'),reverse=True))
        candidates.extend(sorted(old.glob(f'seeds20_*/seed_{seed}'),reverse=True))
        candidates.extend(sorted(old.glob('full_*'),reverse=True))
    for candidate in candidates:
        if all((candidate/f).is_file() for f in ('complete.json','raw.csv','manifest.json')):
            m = read_json(candidate/'manifest.json')
            if m['seed']==seed and len(m['shapes'])==100:
                return candidate.resolve()
    if explicit:
        raise ValueError('Expected a complete 100-shape run matching --seed in --baseline')
    return None


def spread(items, limit):
    if limit <= 0:
        return []
    if len(items) <= limit:
        return items
    if limit == 1:
        return [items[(len(items)-1)//2]]
    return [items[round(i*(len(items)-1)/(limit-1))] for i in range(limit)]


def select_shapes(all_shapes, cutoff, small, large, take_all):
    shapes = sorted({(r['h'],r['w']) for r in all_shapes},key=lambda hw:(math.prod(hw),hw))
    if len(shapes)!=len(all_shapes) or any(min(hw)<64 or any(v%32 for v in hw) for hw in shapes):
        raise ValueError('Expected distinct stride-32-aligned H,W')
    low=[hw for hw in shapes if math.prod(hw)<=cutoff]
    high=[hw for hw in shapes if math.prod(hw)>cutoff]
    chosen=shapes if take_all else spread(low,small)+spread(high,large)
    if len({h*w for h,w in chosen})<4 or not any(h*w<=cutoff for h,w in chosen):
        raise ValueError('Need at least four distinct areas and one small shape; adjust cutoff or counts')
    return chosen


class CSV:
    def __init__(self,path):
        self.file=path.open('x',newline='')
        self.writer=None
    def row(self,row):
        if self.writer is None:
            self.writer=csv.DictWriter(self.file,fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow(row)
    def flush(self):
        self.file.flush()
    def close(self):
        self.file.close()
