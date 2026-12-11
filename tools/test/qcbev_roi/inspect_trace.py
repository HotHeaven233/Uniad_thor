"""Read real active patches before spending GPU time on alternative crops."""
import argparse
import json
from collections import Counter
from pathlib import Path
from geometry import candidates, key

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--trace",type=Path,required=True)
    p.add_argument("--halo",type=int,default=32)
    p.add_argument("--batch",type=int,default=4)
    a=p.parse_args()
    counts=Counter()
    for row in json.loads((a.trace/"geometry.json").read_text()):
        for ids in row["patches"]:
            if not ids:
                continue
            _,ps=candidates(row["H"],row["W"],row["rows"],row["cols"],tuple(ids),a.halo,a.batch)
            def pixels(plan):
                return sum(n*h*w for n,h,w in map(key,plan))
            counts["active"]+=1
            counts["separable"]+=len(ps["serial"])>1
            for name,plan in ps.items():
                counts[name]+=pixels(plan)
                counts[name+"_less"]+=pixels(plan)<pixels(ps["union"])
    print("Active camera-frames:",counts["active"],"separable:",counts["separable"])
    for name in ("union","serial","bucket","maxbatch","strips"):
        print(name,"processed/enclosing pixels:",round(counts[name]/max(1,counts["union"]),3),
              "camera-frames with fewer pixels:",counts[name+"_less"])
