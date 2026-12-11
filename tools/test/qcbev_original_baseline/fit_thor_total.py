import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls


def flag(s):
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


def fit_plan(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    zero = x == 0
    if not zero.any() or zero.all():
        raise ValueError("标定集需要同时包含零占用和正占用样本")
    xp, yp = x[~zero], y[~zero]
    if len(np.unique(xp)) >= 2:
        intercept, slope = nnls(np.column_stack([np.ones(len(xp)), xp]), yp)[0]
    else:
        intercept, slope = yp.mean(), 0.0
    return dict(zero=float(y[zero].mean()), intercept=float(intercept),
                slope=float(slope), n_zero=int(zero.sum()), n_positive=int((~zero).sum()))


def plan_pred(m, x):
    x = np.asarray(x, float)
    return np.where(x <= 0, m["zero"], m["intercept"] + m["slope"] * x)


def stats(s):
    return {"n": len(s), "mean_ms": s.mean(), "p50_ms": s.median(),
            "p95_ms": s.quantile(.95)}


parser = argparse.ArgumentParser()
parser.add_argument("--data", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
a = parser.parse_args()
cases = ["E700", "E900", "E1100", "E1300", "E1500"]
stage_cols = ["T_track", "T_map", "T_motion", "T_occ", "T_plan",
              "T_sched", "T_wakeup", "T_misc"]
parts = []
tokens = None

for case in cases:
    source = a.data / case
    if not (source / "deadline.csv").is_file():
        raise SystemExit(f"缺少已完成的档位：{source}")
    d = pd.read_csv(source / "frames.csv").sort_values("frame_idx").copy()
    ids = d["token"].tolist()
    if len(ids) != 500 or len(set(ids)) != 500:
        raise ValueError(f"{case} 需要 500 个唯一帧")
    if tokens is not None and tokens != ids:
        raise ValueError(f"{case} 与其他档位的帧或顺序不同")
    tokens = ids

    # 必须先从完整序列取历史；未调度帧也可能影响下一帧 planning。
    d["prev_occ"] = d.groupby("scene_token", sort=False)["plan_occ_num"].shift()
    d["path"] = np.where(flag(d["scheduled"]), "scheduled", "unscheduled")
    d["case"] = case
    d = d.loc[~flag(d["is_warmup"])].copy()

    # 原版关闭 wakeup 或本帧没有运行调度时，相应计时字段为空。
    for col in ["T_wakeup", "T_sched"]:
        if col not in d:
            d[col] = 0.
        d[col] = d[col].fillna(0.)
    required = stage_cols + ["forward_wall_ms", "bev_ms", "plan_occ_num"]
    if not np.isfinite(d[required].to_numpy(float)).all():
        raise ValueError(f"{case} 部分实际计时或占用字段缺失")
    d["fixed_actual"] = d.forward_wall_ms - d.bev_ms - d.T_plan
    d["outside_stages"] = d.forward_wall_ms - d.bev_ms - d[stage_cols].sum(axis=1)
    parts.append(d)

data = pd.concat(parts, ignore_index=True)
scenes = list(dict.fromkeys(data.scene_token))
if len(scenes) < 3:
    raise SystemExit("独立场景不足，无法同时做跨场景标定和验证")
rng = np.random.default_rng(3260233994)
pool = np.array(scenes[1:])  # 首个已分析场景只进入标定集
held = set(rng.choice(pool, size=max(1, len(scenes)//3), replace=False).tolist())
data["split"] = np.where(data.scene_token.isin(held), "validation", "calibration")

a.out.mkdir(parents=True, exist_ok=True)
profile = []
for (split, case, path), g in data.groupby(["split", "case", "path"]):
    for col in stage_cols + ["outside_stages", "fixed_actual"]:
        profile.append(dict(split=split, case=case, path=path, stage=col, **stats(g[col])))
pd.DataFrame(profile).to_csv(a.out / "stage_profile.csv", index=False)

s = data.loc[(data.path == "scheduled") & data.prev_occ.notna()].copy()
required = ["fixed_est_ms", "planning_budget_est_ms", "prev_occ", "plan_occ_num"]
if not np.isfinite(s[required].to_numpy(float)).all():
    raise ValueError("正式调度帧缺少预算估计字段")
tr = s.loc[s.split == "calibration"]
va = s.loc[s.split == "validation"].copy()
if tr.empty or va.empty:
    raise ValueError("标定或验证缺少调度帧")

physical = fit_plan(tr.plan_occ_num, tr.T_plan)
online = fit_plan(tr.prev_occ, tr.T_plan)

# 校准现有 C 固定开销估计。允许缩小峰值造成的波动，保留在线适应。
x = tr.fixed_est_ms.to_numpy(float)
y = tr.fixed_actual.to_numpy(float)
xc = x - x.mean()
gain = float(np.clip(xc @ (y-y.mean()) / (xc @ xc), 0, 1)) if xc @ xc > 0 else 0.
offset = float(y.mean() - gain*x.mean())

model = {
    "planning_current_occ_diagnostic": physical, "planning_prev_occ_online": online,
    "fixed_gain": gain, "fixed_offset": offset,
    "calibration_scenes": sorted(set(tr.scene_token)),
    "validation_scenes": sorted(held),
    "calibration_case_frames": len(tr), "validation_case_frames": len(va),
}
(a.out / "thor_total.json").write_text(json.dumps(model, indent=2) + "\n")

va["new_plan"] = plan_pred(online, va.prev_occ)
va["new_fixed"] = np.maximum(0., offset + gain * va.fixed_est_ms)
actual_total = va.fixed_actual + va.T_plan
checks = [
    ("plan_old", va.T_plan, va.planning_budget_est_ms),
    ("plan_new_online", va.T_plan, va.new_plan),
    ("plan_current_occ_diagnostic", va.T_plan, plan_pred(physical, va.plan_occ_num)),
    ("fixed_old", va.fixed_actual, va.fixed_est_ms),
    ("fixed_new", va.fixed_actual, va.new_fixed),
    ("nonBEV_old", actual_total, va.fixed_est_ms + va.planning_budget_est_ms),
    ("nonBEV_new", actual_total, va.new_fixed + va.new_plan),
]
rows = []
for name, actual, pred in checks:
    err = np.asarray(actual) - np.asarray(pred)
    rows.append(dict(model=name, MAE_ms=np.abs(err).mean(),
                     mean_actual_minus_pred_ms=err.mean(),
                     P95_actual_minus_pred_ms=np.quantile(err, .95)))
report = pd.DataFrame(rows)
report.to_csv(a.out / "heldout_prediction.csv", index=False)
print("本帧占用成本曲线", physical)
print("上一帧占用在线预测", online)
print(f"固定开销新预测 = max(0, {offset:.3f} + {gain:.4f} × C原预测)")
print(f"验证集 {len(held)} 个场景，{len(va)} 条档位-帧记录")
print(report.round(2).to_string(index=False))
print("输出", a.out.resolve())
