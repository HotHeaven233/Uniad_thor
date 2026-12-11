import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(sys.argv[1])
src = Path((out / "source.txt").read_text().strip())
d = pd.read_csv(src).sort_values("frame_idx").head(100).copy()

def flag(s):
    v = s.astype(str).str.lower()
    if not v.isin(["true", "false", "1", "0", "1.0", "0.0"]).all():
        raise ValueError(f"无法识别布尔字段 {s.name}")
    return v.isin(["true", "1", "1.0"])

def summary(x):
    x = np.asarray(x, dtype=float)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("计时样本为空或存在无效值")
    return dict(n=len(x), mean_ms=float(x.mean()),
                p50_ms=float(np.median(x)), p95_ms=float(np.percentile(x, 95)),
                max_ms=float(x.max()))

def errors(actual, predicted):
    e = np.asarray(actual, float) - np.asarray(predicted, float)
    return dict(n=len(e), MAE_ms=float(np.abs(e).mean()),
                mean_actual_minus_pred_ms=float(e.mean()),
                P95_actual_minus_pred_ms=float(np.percentile(e, 95)))

if d.frame_idx.tolist() != list(range(100)) or d.token.nunique() != 100:
    raise SystemExit("前100帧不连续或 token 重复")
if not np.isfinite(d["plan_occ_num"]).all() or (d["plan_occ_num"] < 0).any():
    raise SystemExit("有效占用计数缺失或异常")

# 先取历史，再去掉预热。原版在换场景时把历史占用重置为0。
d["prev_occ"] = d.groupby("scene_token", sort=False)["plan_occ_num"].shift().fillna(0)
d["warm"] = flag(d.is_warmup)
d["sched"] = flag(d.scheduled)
if d.loc[d.warm, "frame_idx"].tolist() != list(range(5)):
    raise SystemExit("预热标记与前5帧不一致")

v = d.loc[~d.warm].copy()
scheduled = v.loc[v.sched].copy()

# 用正常全量更新帧测式(12)，排除场景启动和初始化路径。
full_mask = (~v.sched) & v.n_bev_queries.eq(40000)
for col in ["scene_bootstrap_full", "scheduler_runtime_initialized",
            "greedy_init_executed"]:
    if col in v:
        full_mask &= ~v[col].fillna(0).astype(float).ne(0)
full = v.loc[full_mask].copy()
if full.empty or scheduled.empty:
    raise SystemExit(f"缺少所需执行路径：正常全量帧 {len(full)}，调度帧 {len(scheduled)}")

# 论文的离线 planning 曲线：用本帧工作量解释本帧耗时。
n = v.plan_occ_num.to_numpy(float)
t = v.T_plan.to_numpy(float)
if not np.isfinite(t).all():
    raise SystemExit("T_plan 含无效值")
pos = n > 0
if not (~pos).any() or len(np.unique(n[pos])) < 2:
    raise SystemExit(f"占用覆盖不足：零占用帧 {(~pos).sum()}，正占用不同取值 {len(np.unique(n[pos]))}")
theta, b = np.polyfit(n[pos], t[pos], 1)
idle = float(t[~pos].mean())

def predict(x):
    x = np.asarray(x, float)
    return np.where(x == 0, idle, theta*x + b)

positive_error = t[pos] - predict(n[pos])
sst = float(((t[pos] - t[pos].mean())**2).sum())
r2 = float(1 - (positive_error**2).sum()/sst) if sst > 0 else None

full["down_fixed_ms"] = full.forward_wall_ms - full.bev_ms - full.T_plan
full_cost = {
    "T_full": summary(full.forward_wall_ms),
    "T_bev_full": summary(full.bev_ms),
    "T_plan_calib": summary(full.T_plan),
    "T_down_fixed": summary(full.down_fixed_ms),
}
sched_cost = summary(scheduled.T_sched)
init_cost = None
if "greedy_init_call_wall_ms" in d:
    init_calls = d.greedy_init_call_wall_ms.dropna()
    if len(init_calls):
        init_cost = summary(init_calls)

# 对照使用同一组正式调度帧，让旧、新在线预测的误差可比较。
actual = scheduled.T_plan
new_pred = predict(scheduled.prev_occ)
old_pred = scheduled.planning_budget_est_ms
if not np.isfinite(old_pred).all():
    raise SystemExit("调度帧缺少原版 planning 预测")
checks = {
    "current_occ_fit_same_samples": errors(t, predict(n)),
    "previous_occ_new_same_samples": errors(actual, new_pred),
    "previous_occ_old_same_samples": errors(actual, old_pred),
}

result = {
    "source": str(src), "frames": len(d), "postwarm": len(v),
    "scenes_postwarm": int(v.scene_token.nunique()),
    "full_calibration_frames": len(full), "scheduled_frames": len(scheduled),
    "plan": {"idle_ms": idle, "theta_ms_per_occ": float(theta),
             "positive_intercept_ms": float(b), "positive_R2": r2,
             "zero_frames": int((~pos).sum()), "positive_frames": int(pos.sum()),
             "positive_occ_min": int(n[pos].min()), "positive_occ_max": int(n[pos].max())},
    "full_path": full_cost, "scheduled_T_sched": sched_cost,
    "startup_solver_call": init_cost, "configured_margin_ms": 40,
    "prediction_errors": checks,
}
(out / "thor_paper_cost100.json").write_text(
    json.dumps(result, indent=2, allow_nan=False) + "\n")

table = []
for name, g in [("正常全量更新", full), ("正式调度", scheduled)]:
    for col in ["T_track", "T_map", "T_motion", "T_occ", "T_plan"]:
        table.append({"路径": name, "阶段": col, **summary(g[col])})
stage = pd.DataFrame(table)
stage.to_csv(out / "downstream_stages100.csv", index=False)

print(f"前100帧，预热后 {len(v)} 帧；正常全量校准 {len(full)} 帧；正式调度 {len(scheduled)} 帧")
print("\n① Planning 拟合")
print(json.dumps(result["plan"], indent=2))
print("\n② 论文式(12)，单位 ms")
print(pd.DataFrame(full_cost).T.round(3).to_string())
print("\n③ 正式调度耗时，单位 ms")
print(sched_cost)
print("初始化求解调用（单列）：", init_cost)
print("\n④ Planning 误差，正偏差表示低估，单位 ms")
print(pd.DataFrame(checks).T.round(3).to_string())
print("\n⑤ 下游分阶段实测，单位 ms")
print(stage.round(3).to_string(index=False))
print("\n保存到", out.resolve())
