"""CPU-side audit for completed paired measurements."""
import csv
import json
import math


METRICS = ['core_ms','wrapper_ms','warp_ms','e2e_ms']


def read_results(out, require_done=True):
    if require_done and not (out/'COMPLETE').is_file():
        raise ValueError(f'Run incomplete: {out}')
    plan=json.loads((out/'plan.json').read_text())
    settings=plan['settings']
    expected={(i,q,a) for i in range(settings['scenes']) for q in settings['queries']
              for a in settings['variants']}
    with (out/'validation.csv').open() as f:
        checked=list(csv.DictReader(f))
    if len(checked)!=len(expected) or {(int(r['pair']),int(r['q']),r['variant']) for r in checked}!=expected:
        raise ValueError('Validation rows do not match plan')
    if any(not math.isfinite(float(r['max_abs_error'])) for r in checked):
        raise ValueError('Numerical validation contains a nonfinite error')
    seen={}
    paired={}
    with (out/'timings.csv').open() as f:
        for r in csv.DictReader(f):
            i,q,a,rep=int(r['pair']),int(r['q']),r['variant'],int(r['repeat'])
            key=(i,q,a,rep)
            if key in seen or (i,q,a) not in expected or not 0<=rep<settings['repeats']:
                raise ValueError(f'Unexpected timing: {key}')
            pair=plan['pairs'][i]
            if r['scene']!=pair['scene'] or int(r['frame'])!=pair['measured']:
                raise ValueError('Scene or frame mismatch')
            identity=(r['sample'],r['mask_hash'])
            if paired.setdefault((i,q),identity)!=identity:
                raise ValueError('Unmatched query set or sample token')
            values={k:float(r[k]) for k in METRICS}
            if not all(math.isfinite(v) and v>0 for v in values.values()):
                raise ValueError(f'Invalid measurement: {key}')
            seen[key]=values
    if len(seen)!=len(expected)*settings['repeats']:
        raise ValueError('Missing timings')
    return plan,seen
