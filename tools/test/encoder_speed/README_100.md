本包在原版 encoder_speed 基础上新增 generate_100.py、plot_100.py、scatter_design.py。保留原采集器和主模型 forward 内的 CUDA event 边界。从 UniAD 仓库根目录运行：

```bash
P=tools/test/encoder_speed
SEED=3260233994
RUN="work_dirs/Thor_Encoder_AB100_${SEED}"
python "$P/generate_100.py" --seed "$SEED" --optimized B --run-dir "$RUN"
python "$P/plot_100.py" --run-dir "$RUN"
```

每个种子在 [32,39999] 的 100 个不相交区间各取一个整数，复用早期实验的随机数规则。测量阶段的 100 个 Q 都运行 selective forward。历史帧用完整 encoder 建立真实缓存；历史帧不进入散点。相同场景和 Q 下，优化前后共用随机 query ID 和样本。默认与原版 A 比较的是 B（紧凑布局），也可指定 C、D、W；更换优化版本时另设结果目录。W 包含额外的 wrapper 级 warp 优化；这三张图的时延只包含 encoder core，wrapper 时间仍保存在 timings.csv。

默认 3 个场景、2 轮；每个模式每个 Q 的六个测量取中位数。独立图使用相同坐标范围，直线仅在采样范围内用全部 100 个 Q 的中位数拟合。对比图下方显示相同场景、Q 和轮次的 A/优化逐对比值的中位数。数据目录里的 encoder_100_points.csv 和 encoder_100_fit.json 分别记录画图用的点和拟合参数。仅绘图无需 GPU。相同设置的完整目录可复用。
