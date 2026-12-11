"""CPU-only helpers shared by the three phase entry points."""
import csv
import fcntl
import json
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
