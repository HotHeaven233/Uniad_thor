import argparse
from pathlib import Path

import numpy as np
import pandas as pd

STAGES = ["T_track", "T_map", "T_motion", "T_occ", "T_plan"]
CASES = ["B300", "B500", "B800", "B1000",
         "E700", "E900", "E1100", "E1300", "E1500"]


def load_frames(path):
    d = pd.read_csv(path)
    warm = d["is_warmup"].astype(str).str.lower()
    if not warm.isin(["true", "false", "0", "1"]).all():
        raise ValueError(f"无法识别 is_warmup：{path}")
    d = d.loc[warm.isin(["false", "0"])].copy()
    required = STAGES + ["bev_ms", "forward_wall_ms", "T_resnet", "T_bev_encoder"]
    values = d[required].apply(pd.to_numeric, errors="raise")
    if d.empty or not np.isfinite(values.to_numpy()).all():
        raise ValueError(f"预热后缺少完整阶段计时：{path}")
    d[required] = values
    d["heads_ms"] = d[STAGES].sum(axis=1)
    d["nonbev_ms"] = d["forward_wall_ms"] - d["bev_ms"]
    return d


def downstream(path):
    d = load_frames(path)
    print(f"\n下游实测来源 {path}，预热后 {len(d)} 帧")
    cols = STAGES + ["heads_ms", "nonbev_ms"]
    print(d[cols].quantile([0.5, 0.95]).rename(
        index={0.5: "P50", 0.95: "P95"}).round(2).to_string())


def case_report(root, case):
    dest = root / case
    d = load_frames(dest / "frames.csv")
    if len(d) != 15 or d["token"].nunique() != 15:
        raise ValueError(f"{case} 应有 15 个不同的预热后帧，实际 {len(d)} 行")
    scheduled = d["scheduled"].astype(str).str.lower().isin(["true", "1"])
    deadline = int(case[1:])
    metric = "bev_ms" if case.startswith("B") else "forward_wall_ms"
    d["mode"] = np.where(scheduled, "调度", "未调度")
    d["margin_ms"] = deadline - d[metric]
    d["hit"] = d["margin_ms"] >= 0
    cols = ["frame_idx", "mode", "greedy_budget_ms", "n_bev_queries",
            "T_resnet", "T_bev_encoder", "bev_ms", *STAGES,
            "heads_ms", "nonbev_ms", "forward_wall_ms", "margin_ms", "hit"]
    d[cols + ["token"]].to_csv(dest / "postwarm_frames.csv", index=False)
    print(f"\n===== {case} | {metric} ≤ {deadline} ms | 预留 40 ms =====")
    print(d[cols].round(2).to_string(index=False, na_rep="—"))
    print(f"达标 {int(d['hit'].sum())}/{len(d)}；"
          f"P50 {d[metric].median():.2f} ms；P95 {d[metric].quantile(.95):.2f} ms")
    return d, metric


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prior", "case", "all"])
    p.add_argument("root", type=Path)
    p.add_argument("case", nargs="?", choices=CASES)
    a = p.parse_args()
    if a.action == "prior":
        paths = sorted(a.root.glob("validation*/B450_f*/deadline.csv"),
                       key=lambda p: p.stat().st_mtime, reverse=True)
        for path in paths:
            try:
                downstream(path.with_name("frames.csv"))
                return
            except (KeyError, ValueError, OSError):
                continue
        print("未找到完整的已有下游记录，将用第一档 B300 测量。")
        return
    if a.action == "case":
        if a.case is None:
            p.error("case 模式需要档位")
        case_report(a.root, a.case)
        if a.case == "B300":
            downstream(a.root / a.case / "frames.csv")
        return

    rows = []
    reference = None
    for case in CASES:
        d = load_frames(a.root / case / "frames.csv")
        tokens = d["token"].tolist()
        if len(tokens) != 15 or len(set(tokens)) != 15:
            raise ValueError(f"{case} 预热后帧数异常")
        if reference is None:
            reference = tokens
        elif tokens != reference:
            raise ValueError(f"{case} 与 B300 的测试帧或顺序不同")
        table = pd.read_csv(a.root / case / "deadline.csv")
        rows.append(table.loc[table["subset"] != "all_frames"])
    summary = pd.concat(rows, ignore_index=True)
    summary.to_csv(a.root / "summary.csv", index=False)
    print("\n===== 九档达标率：预热后全部帧 =====")
    print(summary.loc[summary["subset"] == "after_warmup"].round(2).to_string(index=False))
    print(f"\n调度与未调度帧的分组达标率也已保存到 {a.root / 'summary.csv'}")


if __name__ == "__main__":
    main()
