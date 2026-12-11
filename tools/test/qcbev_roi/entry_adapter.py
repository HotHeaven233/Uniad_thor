"""Adapt only the known optimizer and timed forward inside the installed baseline."""
import ast


def patch_entry(source):
    tree=ast.parse(source)
    marks=[]
    for node in ast.walk(tree):
        if isinstance(node,ast.Expr):
            v=node.value
            if isinstance(v,ast.Call) and ast.unparse(v)=="ensure_scene_table(model, metas)":
                marks.append(("prepare",node))
        elif isinstance(node,ast.Return) and node.value is not None:
            if ast.unparse(node.value)=="original_solver(*a, **kw)":
                marks.append(("solve",node))
    for tag in ("prepare","solve"):
        if sum(k==tag for k,_ in marks)!=1:
            raise RuntimeError(f"Unrecognized run_total_paper100.py ({tag} anchor). See installed source.")
    lines=source.splitlines(keepends=True)
    for kind,node in sorted(marks,key=lambda mark:mark[1].lineno,reverse=True):
        space=" "*node.col_offset
        if kind=="prepare":
            lines.insert(node.end_lineno,space+"experiment.prepare(model, metas, forward_sig.bind(model,*a,**kw).arguments['img'])\n")
        else:
            lines[node.lineno-1:node.end_lineno]=[
                space+"if __import__('sys')._getframe(1).f_code.co_name == '_initialize_scheduler_runtime_for_scene':\n",
                space+"    return original_solver(*a, **kw)\n",
                space+"return experiment.solve(original_solver, a, kw)\n"]
    result="".join(lines)
    compile(result,"<QC-BEV runner>","exec")
    return result
