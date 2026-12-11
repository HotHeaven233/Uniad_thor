import argparse
import inspect
import json
import os
import runpy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--cost", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--frames", required=True, type=int)
    parser.add_argument("--case", required=True, choices=["B300", "B500", "B800", "B1000", "E700", "E900", "E1100", "E1300", "E1500"])
    parser.add_argument("--seed", type=int, default=3260233994)
    args = parser.parse_args()
    is_bev = args.case.startswith("B")
    deadline_ms = int(args.case[1:])
    reserve_ms = 40
    internal_ms = deadline_ms - reserve_ms

    repo = args.repo.resolve()
    out = args.out.resolve()
    ckpt = args.ckpt.resolve(strict=True)
    cost_path = args.cost.resolve(strict=True)
    entry = repo / "tools/test_subset.py"
    if args.frames <= 5:
        parser.error("--frames 要大于 5，以保留预热后的帧")
    out.mkdir(parents=True, exist_ok=False)
    cost = json.loads(cost_path.read_text())
    params = cost["scheduler_kwargs"]
    required = {
        "resnet_base_ms", "resnet_slope_ms", "resnet_flat_area",
        "bev_init_ms", "bev_slope_ms",
    }
    if set(params) != required or not all(np.isfinite(v) and v > 0 for v in params.values()):
        raise ValueError(f"无效的 Thor 调度系数: {params}")

    os.chdir(repo)
    sys.path[:0] = [str(repo), str(repo / "tools")]
    os.environ.update({
        "UNIAD_LATENCY_PATH": str(out / "component_mean.csv"),
        "UNIAD_LATENCY_FRAMES": "-1",
        "UNIAD_WARMUP_FRAMES": "5",
        "UNIAD_LATENCY_E2E_ONLY": "0",
        "UNIAD_LATENCY_TRACE_PATH": "",
    })
    from projects.mmdet3d_plugin.uniad.detectors import uniad_track as track
    from projects.mmdet3d_plugin.uniad.detectors.uniad_e2e import UniAD
    from projects.mmdet3d_plugin.utils.latency_profiler import get_timer

    from paper100_budget_runtime import install
    install()

    original_solver = track.lex_tier_greedy
    original_forward = UniAD.forward_test
    forward_sig = inspect.signature(original_forward)
    solver_calls = 0
    greedy_init_done = False
    checked_scenes = set()
    rows = []

    def thor_solver(*a, **kw):
        nonlocal solver_calls, greedy_init_done
        if not required.issubset(kw):
            raise RuntimeError("当前版本的调度器调用参数与预期不一致")
        kw.update(params)
        solver_calls += 1
        if not greedy_init_done:
            caller_name = sys._getframe(1).f_code.co_name
            if caller_name == "_initialize_scheduler_runtime_for_scene":
                from projects.mmdet3d_plugin.utils import bev_scheduler

                original_budget = float(kw["budget"])
                warm_budget = max(original_budget, 300.0)
                kw["budget"] = warm_budget

                core = getattr(bev_scheduler, "_greedy_core_numba", None)
                signatures_before = len(getattr(core, "signatures", ()))
                t0 = time.perf_counter()
                result = original_solver(*a, **kw)
                elapsed = (time.perf_counter() - t0) * 1000.0
                signatures_after = len(getattr(core, "signatures", ()))

                greedy_init_done = True
                get_timer().add_meta(
                    greedy_init_executed=1,
                    greedy_init_original_ms=original_budget,
                    greedy_init_effective_ms=warm_budget,
                    greedy_init_call_wall_ms=elapsed,
                    greedy_numba_signatures_before=signatures_before,
                    greedy_numba_signatures_after=signatures_after,
                )
                print(
                    f"[greedy warmup] original_budget={original_budget:.2f} "
                    f"warm_budget={warm_budget:.2f} solver_call={elapsed:.2f} ms "
                    f"numba_signatures={signatures_before}->{signatures_after}",
                    flush=True,
                )
                return result
        return original_solver(*a, **kw)

    def ensure_scene_table(model, metas):
        scene = metas[0]["scene_token"]
        if scene in checked_scenes:
            return
        cfg = model.offline_config
        if not cfg["query_mode"] or cfg["build_mode"]:
            raise RuntimeError("本实验需要原版 QC-BEV 的离线表查询模式")
        table_path = Path(model._scene_table_dir) / f"{scene}.pkl"
        if not table_path.is_file() or table_path.stat().st_size == 0:
            print(f"准备原版场景依赖表 {scene}，此步骤在计时外", flush=True)
            table = track.build_patch_dependency_table(
                pc_range=model.pc_range,
                lidar2img=track.extract_lidar2img(metas),
                img_shape=metas[0]["img_shape"][0][:2],
                bev_h=model.bev_h, bev_w=model.bev_w,
                num_points_in_pillar=model.pts_bbox_head.transformer.encoder.num_points_in_pillar,
                n_patch_h=cfg["n_patch_h"], n_patch_w=cfg["n_patch_w"],
                patch_expand=cfg["patch_expand"],
            )
            track.save_scene_table(scene, table, model._scene_table_dir)
        checked_scenes.add(scene)

    def measured_forward(model, *a, **kw):
        metas = forward_sig.bind(model, *a, **kw).arguments["img_metas"][0]
        ensure_scene_table(model, metas)
        timer = get_timer()
        before = len(timer.records)
        calls_before = solver_calls
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = original_forward(model, *a, **kw)
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - start) * 1000

        if len(timer.records) != before + 1:
            raise RuntimeError("一次 forward 未对应一条原版逐帧记录")
        if model.patch_dep_table is None:
            raise RuntimeError(f"原版模型未加载场景依赖表: {metas[0]['scene_token']}")
        r = dict(timer.records[-1])
        r["forward_wall_ms"] = wall_ms
        r["case"] = args.case
        r["deadline_ms"] = deadline_ms
        r["reserve_ms"] = reserve_ms
        r["internal_target_ms"] = internal_ms
        r["bev_ms"] = float(r["T_resnet"]) + float(r["T_bev_encoder"])
        r["scheduled"] = "budget_used_ms" in r
        r["solver_calls"] = solver_calls - calls_before
        if r["scheduled"]:
            if r["solver_calls"] == 0:
                raise RuntimeError("正式调度绕过了 Thor 系数")
            if is_bev and not np.isclose(r["greedy_budget_ms"], internal_ms):
                raise RuntimeError(f"实际 BEV 预算异常: {r['greedy_budget_ms']}")
            if not is_bev and (
                not np.isclose(r["target_budget_ms"], internal_ms)
                or np.isfinite(r["configured_bev_budget_ms"])
            ):
                raise RuntimeError(f"{args.case} 未按预期使用动态 BEV 预算")
            r["q_extra"] = int(r["n_bev_queries"]) - int(r["n_queries_updated"])
            r["bev_minus_solver_ms"] = r["bev_ms"] - float(r["budget_used_ms"])
        rows.append(r)
        return result

    track.lex_tier_greedy = thor_solver
    UniAD.forward_test = measured_forward
    (out / "thor_cost.json").write_text(json.dumps(cost, indent=2) + "\n")
    budget_args = (["--budget-ms", "9999", "--bev-budget-ms", str(internal_ms)]
                   if is_bev else ["--budget-ms", str(internal_ms)])
    sys.argv = [
        str(entry), "--frames", str(args.frames),
        "projects/configs/stage2_e2e/base_e2e.py", str(ckpt),
        "--launcher", "pytorch", "--inference-only", "--latency-frames", "-1",
        "--seed", str(args.seed), *budget_args,
        "--out", str(out / "results.pkl"), "--tmpdir", str(out / "collect"),
        "--cfg-options", "dist_params.backend=gloo", "data.workers_per_gpu=0",
    ]
    print("Thor scheduler coefficients:", params, flush=True)
    try:
        runpy.run_path(str(entry), run_name="__main__")
    finally:
        track.lex_tier_greedy = original_solver
        UniAD.forward_test = original_forward
        if rows:
            pd.DataFrame(rows).to_csv(out / "frames.csv", index=False)

    df = pd.DataFrame(rows)
    if len(df) != args.frames or df["token"].nunique() != args.frames:
        raise RuntimeError(f"帧数或唯一 token 数异常，预期 {args.frames}，实际记录 {len(df)}")
    active = df.loc[~df["is_warmup"] & df["scheduled"]]
    if active.empty:
        raise RuntimeError("预热后没有正式调度帧，请检查场景表和调度器配置")
    if not np.isfinite(df[["bev_ms", "forward_wall_ms"]].to_numpy()).all():
        raise RuntimeError("逐帧计时含有非有限值")

    metric = "bev_ms" if is_bev else "forward_wall_ms"
    deadline = deadline_ms
    summary = []
    for name, part in [
        ("all_frames", df),
        ("after_warmup", df.loc[~df["is_warmup"]]),
        ("scheduled_after_warmup", active),
        ("unscheduled_after_warmup", df.loc[~df["is_warmup"] & ~df["scheduled"]]),
    ]:
        if part.empty:
            continue
        t = part[metric]
        summary.append(dict(
            case=args.case, subset=name, metric=metric, budget_ms=deadline,
            frames=len(t), hits=int((t <= deadline).sum()),
            hit_pct=100 * (t <= deadline).mean(), p50_ms=t.median(),
            p95_ms=t.quantile(.95), max_ms=t.max(),
        ))
    report = pd.DataFrame(summary)
    report.to_csv(out / "deadline.csv", index=False)
    print(report.round(2).to_string(index=False), flush=True)
    print("逐帧数据:", out / "frames.csv", flush=True)


if __name__ == "__main__":
    main()
