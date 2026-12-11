# Thor · 随机 BEV Query 的 Encoder 时延

从 UniAD 根目录解压。适配 HotHeaven233/Uniad_thor 的 thor-deploy 提交 8656229d。入口为 tools/test/run_encoder_random.py。依赖仓库已有的 tools/test/encoder_cost/profile_encoder_model_a_thor.py 和 tools/test/roi_cost_v3，以及原有 UniAD 环境、nuScenes 验证数据和 Stage 2 权重。CONFIG、CHECKPOINT 环境变量可覆盖部署路径。默认采用 base_e2e_tf32.py、ckpts/uniad_base_e2e.pth，原始全帧 Backbone，FP32 张量并允许 TF32。

## 模式

在 /home/uestc/uniad 中执行，先激活 /home/uestc/.venvs/uniad/bin/activate。

```bash
python tools/test/run_encoder_random.py data --seed 3260233994
python tools/test/run_encoder_random.py plot --seed 3260233994
python tools/test/run_encoder_random.py auto --seed 3260233994

python tools/test/run_encoder_random.py data
python tools/test/run_encoder_random.py plot
```

- 指定 --seed 就只处理该组；数据已完整时直接复用。0 是有效种子。
- data 只采集，plot 仅读数据并绘图，auto 缺数据才采集然后绘图。
- data 或 auto 省略 --seed 会新建一个含十个不同随机种子的批次。plot 省略 --seed 会读取最近一次批次的清单，绝不重新抽种子。
- 每组保存至 work_dirs/Thor_Encoder_<seed>/。批次清单保存在 work_dirs/Thor_Encoder_batches/<批次>/seeds.json。指定既有批次目录可重绘或续跑（跳过完整种子，未完成的种子从头采集）：
```bash
BATCH="work_dirs/Thor_Encoder_batches/$(cat work_dirs/Thor_Encoder_batches/latest.txt)"
python tools/test/run_encoder_random.py data --batch "$BATCH"
python tools/test/run_encoder_random.py plot --batch "$BATCH"
```
- 修改权重、配置或实现后重做同一种子，请先将旧完整结果目录改名保留；复用以种子及完整性校验为依据。失败尝试保留在 work_dirs/partial_Thor_Encoder_<seed>_*/ 以便排查。

## 采样与真实 forward

1. 使用 200×200 网格。每个种子在整数范围 32 到 39999 中分 100 段，每段随机抽取一个 Query 数；额外实测全量参照点 40000。新版跳过 Q=0；已有完整旧数据时按 CSV 中正数行的偏移读取对应掩码，直接重绘。下限 32 是本实验的选样范围，减少极少量随机位置均不可见的情况。
2. 每个部分数量、每对帧均单独生成随机集合。从 40000 个位置均匀无放回抽取，按索引排序后传入掩码。保留实际选择，不按可见性或置信度重新挑选。运行顺序按种子、场景随机打乱。
3. 默认三个对照场景，每场景取同一对相邻帧；选场景与帧的种子固定在 20261130。各实验种子改变 Query 数、空间位置和执行顺序，固定场景便于比较。同一数量因此有三个有效测量。单组 303 个测量整帧 forward，另有 303 次历史帧预热和开头两次通路预热。十组共 3030 个测量 forward。
4. 使用仓库实测入口的 install、load_ae 和六层 TSA/SCA/FFN 检查。选中集合生效于完整推理 model(return_loss=False, rescale=True, **data) 内部的 encoder.forward。当前实验进程会挂载 selective Encoder 方法。每次重置时序状态，用实际前一帧的 BEV/层缓存；后续任务头继续执行。原模型源文件无需手工编辑。
5. 主指标 encoder_core_ms 使用 core forward 首尾的 CUDA Event，完整 forward 返回并同步后读取，不包含 head 侧准备 update mask 和历史特征 warp。encoder_wrapper_ms 包含仓库 get_bev_features 包装区间，含掩码准备、warp 和 Transformer 准备；e2e_wall_ms 为完整模型同步墙钟时间。这几项范围嵌套，不应相加。CUDA Event 记录当前流的跨度，可包含空闲。既有 60.773 等先导模型若对应 wrapper，应与 encoder_wrapper_ms 对齐边界后比较。
6. q=40000 使用 AE 的 full-with-cache 路径，保留实验计时上下文。全量端点独立显示。其余数量的中位数等权进行全点描述性线性拟合 T_core=f+βQ。该实验单独表征受控 Encoder 成本，不评估 QC-BEV 选择精度或驾驶任务效果。

## 输出

- manifest.json：种子、数量、固定场景及帧索引、模型配置、权重路径、AE blob 哈希、仓库版本与软件环境。
- frames.csv：逐帧 requested/actual Query 数、六层真实执行计数、每相机可见位置数、各计时值、掩码哈希与字节偏移。
- masks.bin：逐行对应 frames.csv 的实际选择掩码，每帧 5000 字节。读取 mask_offset 位置的 5000 字节后，用 numpy.unpackbits(numpy.frombuffer(buf,dtype=numpy.uint8),bitorder="little").reshape(200,200) 还原。
- COMPLETE：完整性校验通过后生成。worker.log：采集日志。
- 仅在绘图后生成 encoder_latency.png（散点与拟合）、points.csv（按实际 Query 数的中位数）、fit.json（截距、斜率、R²、RMSE 和全量端点）。
- 十种子绘图还在批次目录生成 ten_seeds.png（各组部分 Query 曲线与散点）及 seed_fits.csv。

## AE 来源

ae/projects/mmdet3d_plugin/utils/ 下两个文件逐字节取自 HotHeaven233/UniAD-AE-Python 的提交 48def5194246dccf288317fd86b9f661c8c16d24，随附原仓库 Apache-2.0 LICENSE。提交地址 https://github.com/HotHeaven233/UniAD-AE-Python/tree/48def5194246dccf288317fd86b9f661c8c16d24 。Thor 自带的 load_ae 核对 Git blob 哈希并在内存中适配 reference-point 的 clone 和导入位置；无需另外克隆 AE 仓库。
