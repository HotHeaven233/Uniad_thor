from pathlib import Path

base = Path(__file__).with_name("sca_overlap.py")
code = base.read_text()

def change(old, new):
    global code
    if code.count(old) != 1:
        raise SystemExit("sca_overlap.py version mismatch at: " + old)
    code = code.replace(old, new)

change('cases = workloads(vis,a.q,a.seed,cur,real)', '''
        if real is None:
            raise ValueError("A recorded scheduler mask is required")
        cases = {"scheduler": real}''')

change('if stats["high"]["pairs"]<=stats["low"]["pairs"]:',
       'if not stats["scheduler"]["pairs"]:')

change('tail_kernel.build(a.out/"mmcv_source")',
       'tail_kernel.build(a.out.parents[1]/"mmcv_source")')

change('        data_seed = w.PAIR_SEED', '''
        arms = ARMS
        if a.policy:
            from sca_route_eval import pick
            models = json.loads(a.policy.read_text())
            arms = ("q_only", "load", "cached")
        data_seed = w.PAIR_SEED''')

change('        def run(name,arm,check):', '''
        if a.policy:
            g = stats["scheduler"]
            cached = pick(models, "load", a.q, g["pairs"], g["max_cam"])

        def run(name,arm,check):
            route = arm''')

change('                        hits.append(k)', '''
                        nonlocal route
                        if k == 0 and arm == "load":
                            counts = kw["bev_mask"][:,0].any(-1).sum(1).tolist()
                            route = pick(models, arm, len(ids), sum(counts), max(counts))
                        elif k == 0 and arm == "q_only":
                            route = pick(models, arm, len(ids))
                        elif k == 0 and arm == "cached":
                            route = cached
                        hits.append(k)''')

start = code.index('                        hits.append(k)')
end = code.index('                        return y', start)
code = code[:start] + code[start:end].replace('if arm==','if route==') + code[end:]

change('return dict(wrapper_ms=', 'return dict(chosen=route,wrapper_ms=')
change('for arm in ARMS:', 'for arm in arms:')
change('permutations(ARMS)', 'permutations(arms)')
change('    report(a.out)', '    print("Finished", a.out)')
change('    a=p.parse_args()',
       '    p.add_argument("--policy",type=Path)\n    a=p.parse_args()')

dest = base.with_name("sca_route_worker.py")
compile(code, str(dest), "exec")
dest.write_text(code)
print(dest)
