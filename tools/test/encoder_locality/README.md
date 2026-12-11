# UniAD Thor encoder 访存局部性实验

本目录包含早期 AE 基准源码和许可证。沿用 UniAD Thor 仓库的 tools/test/encoder_cost/profile_encoder_model_a_thor.py、roi_cost_v3 工具、数据集和 checkpoint。FP32/TF32、batch=1、200×200 BEV、六层 encoder。测试在真实模型调用内部运行，默认先用一个真实场景和三个正 Q 做验证。

```bash
cd /home/uestc/uniad
source /home/uestc/.venvs/uniad/bin/activate
P=tools/test/encoder_locality
S=3260233994
RUN="work_dirs/Thor_Encoder_Locality_pilot_${S}"
python "$P/generate_data.py" --seed "$S" --run-dir "$RUN" --queries 256 4096 16384 --tile 8 --scenes 1 --repeats 4
python "$P/plot_results.py" --run-dir "$RUN"
```

每个版本使用紧凑 B 路径，SCA、全局 value 投影、FP32、warp、权重和各层输出写回保持同一实现。row 是基准行主序，shuffle 是同一组 ID 随机打乱，tile 是先按 8×8 空间块行主序、再按块内行主序遍历。输入 ID 的随机采样和打乱在模型外；tile 从 row 输入在线计算排序，成本计入 core。后缀 6 表示每层各 gather 一次，后缀 1 表示在 encoder.forward 内只对同一 temporal[:bs] 收集一次，由六层共享。每帧重新生成 history_active。ID 仍用于取位置编码、参考点和写回，TSA 全局采样仍保留完整 value 张量。

每个 Q 在正式计时前运行三个连续帧：历史全量帧、测量帧、第三帧（另一组确定性 ID）。按全球 BEV 行号比较优化输出和六层缓存，检查实际执行 ID 顺序、集合、可见性、投影和 gather 次数，数值容差沿用 rtol=1e-3、atol=1e-4。正式计时每组重新从同一真实全量历史帧开始；不包含数值检查、分段 event 和 profiler 回放。相邻重复轮次反转六组顺序。修改 workload、代码、权重或 tile 时请另取目录。运行失败后保留目录用于诊断。

- timings.csv 记录每帧的 core、wrapper、warp 和 e2e 时延以及规范化 ID 哈希。
- validation.csv 记录执行 ID 哈希、调用次数、数值误差和单独一次诊断 forward 的分段时延。
- summary.csv 按 Q 和版本给出中位数以及分段指标。diag_history_gather_ms 与 diag_tsa_sampling_ms 各自累计该 forward 的对应区间。diag_sca_deformable_ms 为整个 SCA deformable 子模块，diag_ffn_module_ms 为 FFN，diag_order_ms 为 tile 排序；诊断区间有嵌套，不能相加当总时延。
- contrasts.csv 对同一真实帧、Q、repeat 配对；paired_core_speedup 为逐对 baseline/candidate 比值的中位数，paired_core_gain_ms 为逐对毫秒差的中位数，faster_pairs 是变快的配对数。
- 三张图默认对比 row6 与 tile1。用 --after row1 只看 gather 复用，--after tile6 只看 tile 排序。重绘会覆盖同名图片。
- 小试通过后，另取新目录，用 --points100 代替 --queries，并按需设置 --scenes 3 --repeats 4。使用上一版相同的 100 个正 selective Q；Q=0 与 Q=40000 不进入时延散点。

## 可选硬件计数器

profile_one.py 单独运行一次预热配对，然后只在下一次测量调用打 NVTX 标记。若 Thor 的 ncu 可用且允许访问性能计数器，在仓库根目录运行下列命令。范围 tsa_sampling 对应 TSA 自定义采样调用，history_gather 对应历史行读取。每次只抓第一层的采样 kernel 以快速比较同一层。查完整六层可删除 --launch-count 1。先用 ncu --query-metrics 检查本机支持的指标名。缓存控制和重放会影响计数器读数，跨实验保持设置一致。不要把 profiler 的墙钟时间加入加速比。

```bash
for arm in row6 shuffle6 tile6; do
    ncu --nvtx --nvtx-include 'tsa_sampling/' --launch-count 1 \
        --cache-control none --metrics dram__bytes_read.sum,lts__t_sector_hit_rate.pct \
        --csv --log-file "$RUN/ncu_${arm}.csv" \
        python "$P/profile_one.py" --seed "$S" --q 4096 --arm "$arm" --tile 8
done
```
