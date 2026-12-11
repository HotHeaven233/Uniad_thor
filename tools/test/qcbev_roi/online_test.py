import argparse
import json
import os
import time
from pathlib import Path

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    d=p.parse_args().out
    ready=json.loads((d/"READY.json").read_text())
    (d/"START").touch()
    while not (d/"COMPLETE.json").exists():
        if (d/"FAILED.txt").exists():
            raise SystemExit((d/"FAILED.txt").read_text()[-5000:])
        try:
            os.kill(ready["pid"],0)
        except ProcessLookupError:
            if not (d/"COMPLETE.json").exists():
                raise SystemExit((d/"worker.log").read_text(errors="replace")[-5000:])
        time.sleep(.5)
    print((d/"COMPLETE.json").read_text())
    print((d/"data/deadline.csv").read_text())
