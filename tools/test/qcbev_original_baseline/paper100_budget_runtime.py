import json
import math
import os
from pathlib import Path


def install():
    from projects.mmdet3d_plugin.uniad.detectors.uniad_e2e import UniAD
    from projects.mmdet3d_plugin.utils.budget_estimator import BudgetEstimator

    profile = json.loads(Path(os.environ["THOR_PAPER_PROFILE"]).read_text())
    plan = profile["plan"]
    idle = float(plan["idle_ms"])
    intercept = float(plan["positive_intercept_ms"])
    slope = float(plan["theta_ms_per_occ"])
    downstream = float(profile["full_path"]["T_down_fixed"]["mean_ms"])
    scheduler = float(profile["scheduled_T_sched"]["max_ms"])

    if not all(math.isfinite(v) and v >= 0
               for v in (idle, intercept, slope, downstream, scheduler)):
        raise ValueError("Thor profile 中有无效的预算参数")
    if profile["configured_margin_ms"] != 40:
        raise ValueError("采样使用的保险预算与测试入口的 40 ms 不一致")

    def estimate_plan(self, n_occ):
        return idle if n_occ <= 0 else intercept + slope * n_occ

    def estimate_fixed(self):
        # 原版调用方会再单独加 planning。40 ms 已由测试入口扣除。
        return downstream + scheduler

    UniAD._estimate_plan_ms = estimate_plan
    BudgetEstimator.estimate_fixed_ms = estimate_fixed
    print(f"[Thor paper budget] downstream={downstream:.3f} ms, "
          f"scheduler={scheduler:.3f} ms, plan_idle={idle:.3f} ms, "
          f"plan_positive={intercept:.3f}+{slope:.6f}*prev_occ, "
          "margin=40 ms", flush=True)
