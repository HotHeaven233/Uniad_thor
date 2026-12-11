from collections import deque

import numpy as np


def install():
    from projects.mmdet3d_plugin.utils.budget_estimator import BudgetEstimator
    from projects.mmdet3d_plugin.utils.latency_profiler import get_timer

    native_reset = BudgetEstimator.reset_scene
    native_update = BudgetEstimator.update_frame
    native_estimate = BudgetEstimator.estimate_fixed_ms

    def history(estimator):
        if not hasattr(estimator, "_thor_map_track_history"):
            estimator._thor_map_track_history = deque(maxlen=5)
        return estimator._thor_map_track_history

    def reset_scene(self):
        result = native_reset(self)
        history(self).clear()
        return result

    def update_frame(self, stage_times, occ_num, force=False):
        result = native_update(self, stage_times, occ_num, force=force)
        current = get_timer()._cur

        # 只有正式调度帧才有 budget_used_ms。全量刷新不进入这个窗口。
        if "budget_used_ms" in current:
            values = [stage_times.get("T_map"), stage_times.get("T_track")]
            if all(v is not None and np.isfinite(v) and v > 0 for v in values):
                history(self).append(float(sum(values)))
        return result

    def estimate_fixed_ms(self):
        fixed = float(native_estimate(self))
        h = history(self)
        old_pair = sum(float(self._stage_max.get(k, 0.0))
                       for k in ("T_map", "T_track"))
        used = len(h) == h.maxlen
        new_pair = (max(float(np.percentile(h, 80)), h[-1])
                    if used else old_pair)

        get_timer().add_meta(
            map_track_candidate_used=int(used),
            map_track_history_n=len(h),
            map_track_old_est_ms=old_pair,
            map_track_new_est_ms=new_pair,
        )
        return fixed - old_pair + new_pair

    BudgetEstimator.reset_scene = reset_scene
    BudgetEstimator.update_frame = update_frame
    BudgetEstimator.estimate_fixed_ms = estimate_fixed_ms
