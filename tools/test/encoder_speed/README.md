# Thor selective encoder 配对实验

在 /home/uestc/uniad 解压。在现有 UniAD 环境使用仓库的 tools/test/encoder_cost/profile_encoder_model_a_thor.py、tools/test/roi_cost_v3、原始验证集与权重。包内附带上一版使用的两份 AE 基准源文件与许可证，沿用仓库的 blob 校验与 shift 修正。CONFIG 和 CHECKPOINT 可覆盖原来的配置和权重路径。以下命令在仓库根目录执行。

```bash
P=tools/test/encoder_speed
SEED=3260233994
RUN="work_dirs/Thor_Encoder_Speed_${SEED}"
python "$P/generate_data.py" --seed "$SEED" --run-dir "$RUN"
python "$P/plot_results.py" --run-dir "$RUN"
```

基准 A 为原 selective encoder。B 直接传入有序的活跃 ID，在六层之间连续传递紧凑的活跃特征，连续复制同层历史缓存并覆盖活跃行。每层拥有自己的完整缓存；最后的返回值与缓存分开。B 同时将 TSA 的形状常量移出层循环并提前裁剪二维参考点。C 在 B 的基础上每帧构造一次相机可见索引、已打包参考点和可见相机计数，保持原来的相机累加顺序及填充布局。D 增加三维参考点先选后投影，仍每层对全局 TSA value 投影。W 在 D 的基础上复用已变换的最后一层缓存，减少一次 head 的 warp。这些修改只安装在实验使用的已加载模型实例上。

默认 Q 为 256、1024、4096、16384、40000。Q 是实验控制量，具体位置由 --seed、场景编号和 Q 随机选出。Q=40000 经过原来的 full-with-cache 分支，单独画叉号。零 query 不进入采集。默认三个场景，每组重复两次，版本顺序在第二次反转。先做小实验可指定 --variants A B --queries 256 4096 --scenes 1 --repeats 2 并另取目录。改变设置或代码版本时使用新目录。原始代码、参数和结果保留在各自的路径中。

每个场景和 Q 先走“全量历史帧、当前 selective 帧、下一 selective 帧”做单独校验，包括 encoder 输出、六层缓存、活跃参考点投影和相机可见性。先在 A 记录参考张量，再逐个校验优化版本。浮点用 rtol=1e-3、atol=1e-4，可见性逐项相等。单独的诊断 forward 用 CUDA events 观察点投影、TSA、TSA value_proj、SCA、可变形注意力及 FFN。优化版本还记录准备和写回。区间有嵌套，不能相加。小实验与正式测试都经过完整模型 forward。

正式计时重新运行相同真实帧，关闭额外的分段计时和张量快照，保持同一精度 FP32/TF32。随机查询选取和取数不在 core 计时内。core 为 encoder.forward，wrapper 包含 head 的 warp 和准备，e2e 为完整前向墙钟时延。不同版本以相同的全量历史帧重新建立缓存。重复调用同一完整目录会校验并复用数据；中断的目录会保留记录，重新采集请使用新的目录。

- plan.json 保存环境、帧索引、种子和实验设置。
- validation.csv 保存验证误差和单独诊断得到的各区间毫秒数。
- timings.csv 保存逐场景、逐 Q、逐轮、逐版本的原始时延和 ID 哈希。
- summary.csv 保存各版本的时延中位数、逐对增益及加速比的中位数。
- encoder_speedup.png 显示 core 和 wrapper 的实测时延与配对加速比。大于 1 表示加速。
