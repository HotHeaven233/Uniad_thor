# Thor 上的 QC-BEV 多 ROI、CUDA Graph 与 B+C+D2 实验

安装目录为 `/home/uestc/uniad/tools/test/qcbev_roi`。程序以已归档的 QC-BEV Thor 原版为 A，在同一个单 GPU 推理进程内挂接实际 selective forward。适用于 stage2、FP32、batch size 1、6 相机和四个 FPN 层。源码中的 CUDA batch 指同一相机的 ROI 数。全量刷新遵循原版路径。

## 1. 先采集真实输入

在 Thor 的 Bash 中运行。后续命令默认在同一终端执行。每次完整探索采用新 ROOT，已有结果可以按绝对路径继续使用。

```bash
cd /home/uestc/uniad
source /home/uestc/.venvs/uniad/bin/activate
export THOR=$PWD AE=/home/uestc/uniad_qcbev_export
export P="$THOR/tools/test/qcbev_roi"
export ROOT="$THOR/work_dirs/Thor_ROI_Graph_BCD2/$(date +%Y%m%d_%H%M%S)"
export CASE=E900 FRAMES=20 HALO=32 BATCH=4 GRAPHS=16
python "$P/preflight.py" && bash "$P/run.sh" trace
export CATALOG="$ROOT/trace_E900_f20"
python "$P/inspect_trace.py" --trace "$CATALOG" --halo "$HALO" --batch "$BATCH"
```

先读 active camera-frames、separable、各路线的 processed/enclosing pixels。它们分别回答有多少次真的调用相机 backbone、有多少次有多个连通分量、不同裁剪方式实际会处理多少像素。原版依赖表已经扩展图像 patch，很多输入可能非常紧凑。若 20 帧只有单一形状，先扩大 catalog，例如先运行 `FRAMES=100 CASE=E1100 bash "$P/run.sh" trace`，再导出 `CATALOG="$ROOT/trace_E1100_f100"`。设计对照仍可以使用 E900 的 20 帧和独立的锁定轨迹。底层 `--catalog` 支持同时传多个 trace 目录。

## 2. 离线 capture 和在线推理可独立启动

两步用同一个绝对路径。第一步会加载真实权重、预热、离线记录静态 Graph、验证两种输入值的 replay 输出，并实测候选形状的代价。READY 后 worker 持有 Graph 等待第二步。默认等候 7200 秒。`capture.json` 给出实际成功 capture 的形状和数量。离线表可保存复用，下一次独立启动模型会在 READY 前重新建立自己的 Graph。

```bash
export TABLE="$ROOT/discover_h${HALO}_b${BATCH}"
python "$P/offline_capture.py" --mode union --out "$TABLE" --catalog "$CATALOG" \
  --case "$CASE" --frames "$FRAMES" --halo "$HALO" --batch "$BATCH" --graphs "$GRAPHS"
python "$P/online_test.py" --out "$TABLE"
cat "$TABLE/capture.json"
```

也可用 `bash "$P/run.sh" discover` 连续做这两步。两种方式任选。频繁的 `(N,H,W)` 优先 capture，默认最多 16 个，剩余显存保护为 4096 MiB，Graph 分配增长软上限为 2048 MiB。可在首次 discovery 命令上用 `--extra-shape 1x256x512 --extra-shape 2x128x256` 添加候选；有效 H、W 必须适配图像。冻结表之后不再增加在线形状。换权重、GPU、软件、精度或 ROI 参数应建新实验目录。每个 arm 启动前会按同一冻结表重建同一组 Graph，显存不足时会报告错误。

**面积门槛。** 从该档真实 `thor_cost.json` 读取单图原版拐点（现有基线为 176109.568 px）。本实验保守地使用 `N×H×W < knee` 判断一次输入；单个 ROI 较小而整个 batch 超过拐点时使用 eager。这是首版策略，batch 的真实拐点要由 Thor 实测确定。对门槛以下、已 capture 的形状，只有包含输入复制和输出写回的 replay 实测更快才启用。在线遇到新形状直接回退，在线 forward 不调用 capture。

## 3. 做配对对照，检查是否值得分块

```bash
bash "$P/run.sh" check
bash "$P/run.sh" design
```

固定 trace 的 token、原调度器选取/复用的 query 索引和实际相机 patch。保留原版的越界 query 补入，按 token 输出实际 Q 差异。诊断轮开双路径检查，计时轮关闭检查。报告在 `$ROOT/E900_f20_h32_b4_report/{comparison,paired}.csv`。每个 arm 的 `data/frames.csv` 含 forward 内阶段耗时，`routes.json` 含相机、组形状、Graph 次数、查表估计与实测、已知形状标记及像素数。原框面积保存在原版 telemetry，实际计算面积读 `routes.json` 的 `work_pixels`。同一输入的收益用配对差汇总。各档在各自叶目录保存。

| arm | 比较的问题 |
|---|---|
| native / enc | 原版 QC-BEV 与仅加 B+C+D2 |
| union_eager / union | 相同外接框、相同写回，Graph 相对 eager 的实际收益 |
| serial | 分离 ROI，逐个调用 |
| maxbatch | 同相机每至多 BATCH 个 ROI 补到本组最大高和最大宽 |
| bucket | 同相机相同 H、W 组批，余数组直接执行 |
| strips | 将已激活、32 像素对齐的 patch 覆盖分解成不重叠矩形，再按形状组批；可切开带空洞的连通 ROI |
| auto / combined | 每个相机在上述执行方案和原外接框中按查表总耗时选路；combined 另启 B+C+D2 |

分离时给各 ROI 加 halo，并相对原外接框对齐至最粗层 64 像素采样相位。只将 ROI core 的 FPN 特征写回原相机坐标，其余沿用历史特征。分块会改变边界上下文，图像中的空隙也可能保留上一帧特征。准确性要用任务指标检验。各组的 LUT 为相机内 pack → ResNet → FPN → scatter 的同步墙钟中位数；路由、组间竞争、缓存复制等未被完全包含，由实测 `T_resnet` 检验。查表的候选收益不等同于整帧加速。默认若原框形状未知，直接执行原框 eager。小试若 Graph 命中为零，先检查实际输入面积与 `capture.json` 再解释结果。

B 为六层间复用同一组相机可见 query 索引、参考点打包和计数；C 在按相机展开前计算 query 的 offsets 和 attention weights；D2 用 CUDA 核融合采样坐标归一化与加法。仅在支持的选择性 encoder 路径上启用，`COMPLETE.json` 记录命中和数值检查次数。单独的 TSA、warp 实验不在本方案中。默认继承原版精度；需要复现 IEEE 对照时，**从 trace 起每一组**都启用 `export IEEE=1`，新建 ROOT，通过底层命令做 discovery 也加 `--ieee`。容差为 rtol=1e-3、atol=1e-4。

可对 halo 0、32、64 或 batch 2、4 做敏感性实验。更改 HALO/BATCH 后执行 `unset TABLE`，按新的名字重新 discover、check、design。若只想测一个额外候选，直接使用底层两个入口，避免重复跑整套消融。每个输出目录只允许创建一次。

## 4. 再做精度，支持 100/500 帧

```bash
export MODE=auto FRAMES=100
bash "$P/run.sh" trace
bash "$P/run.sh" quality
```

两个 arm 使用相同的 100 帧及对应 trace，形状表仍用上文的 TABLE。将 `FRAMES=500` 可做首 500 帧核验。结果已存在时，可直接执行 `python "$P/accuracy.py" --out "$ROOT/E900_f100_h32_b4_quality_auto"`，复用结果 pickle。每组 `accuracy.json` 包含上游四项摘要（近区占用 IoU、mAP、汽车 minADE、车道 IoU）和 UniAD 定义的 1、2、3 s L2、车体碰撞率（比例）。按相同 token 和帧数比较。首 20 帧的类别覆盖可能不足，以更长子集判断质量。固定工作量的质量实验后，还要对选定的闭环版本和原版运行同样评估。

## 5. 冻结设计后才拟合，并复核调度开销

以下示例假设前面选定了 `MODE=auto HALO=32 BATCH=4` 和已完成的 TABLE。若选了别的路线，请统一替换环境参数。sample 阶段运行实时调度和冻结的执行方案。用 100 帧/档提供足够的 Q 变化。多个预算用同一 scene 切分，训练与留出场景互斥。样本不足会提示增加场景。包含不同 occupancy、Q 和正常全量更新帧才能辨识系数。

```bash
(
 set -e
 export FRAMES=100
 for CASE in E700 E1100 E1500; do export CASE; bash "$P/run.sh" sample; done
 bash "$P/run.sh" fit "$ROOT"/sample_{E700,E1100,E1500}_f100
 # 第一次带新选路成本的在线调度，测其真实 T_sched。
 for CASE in E700 E1100 E1500; do export CASE; TAG=cal_live bash "$P/run.sh" live; done
 FITOUT="$ROOT/fit_final" bash "$P/run.sh" fit "$ROOT"/cal_live_{E700,E1100,E1500}_f100
)
```

首轮输出 `fit/`，闭环复标输出 `fit_final/`。包含 `router.json`、`thor_paper_cost100.json`、`stage_times.csv`、`heldout.csv` 、`latency_fits.png`、`backbone_area_by_batch.png` 和 `shape_area_fits.csv`。面积图按 N 分开展示 eager/replay，每种实测形状一个点；每组至少五种不同面积才拟合平台加线性段，曲线只画在实测区间，仅用于解释批处理面积效应。骨干模型用“所选各组实测 LUT 之和 + 整个相机画布等固定开销”回归。encoder 分别给出实际 Q 的解释曲线以及调度时已知的主动 Q 的在线曲线，后者吸收标定分布中的补入 query。若没有主动 Q=40000 样本，full encoder 用实测全量刷新中位数作标注的代理。缺失的实际 Q=0 样本记录为 null。固定下游、T_sched 和基于有效占用的 planning 重测，保留 40 ms 保险。planning 系数用本帧实际占用标定，调度时和验证预测时使用上一帧占用。

闭环保留原版优先级与贪心提案，对每帧至多四个提案按所选相机路线和主动 Q 重新估价，选满足估算预算且 Q 最大的已试提案。这是有界搜索，可能漏掉更好解；额外计算计入实际 T_sched。最终以未参与选型的场景检查 deadline、不调度帧及精度。若路由求解本身吞掉加速，`stage_times.csv` 和 `frames.csv` 能定位。校准两次是为测到新调度器自己的开销。

## 6. 五档端到端核验

```bash
(
 set -e
 export FITOUT="$ROOT/fit_final" FRAMES=20
 for CASE in E700 E900 E1100 E1300 E1500; do
   export CASE
   bash "$P/run.sh" baseline
   bash "$P/run.sh" live
   python "$P/report.py" --runs "$ROOT/baseline_${CASE}_f20" "$ROOT/live_${CASE}_f20" \
       --out "$ROOT/report_$CASE"
 done
)
```

20 帧用于回归冒烟。论文独立验证可将 `FRAMES=500` 运行 baseline 和 live；使用 `report.py --after-scenes-of "$CATALOG" "$ROOT/sample_E1100_f100" ...` 排除目录中出现过的整个场景。将所有用于选型或标定的其他场景目录也传入。报告列出全部预热后帧、双方均调度帧和当前臂未调度帧的 P50/P95 和命中数；配对看 backbone、encoder、整帧。对两组 500 帧结果各跑一次 accuracy.py；accuracy.json 对应该整个子集，论文如需完全独立的精度集须另用独立序列。

**现场排查。** `worker.log` 为加载、编译、capture 和推理日志。`preflight.py` 对本机原版 runner 入口和真实 SCA 源码做兼容检查；运行在进程内加载改动，不覆写 AE 或原版代码。若环境的 runner 已改变，保留具体异常和对应函数源码；若捕获显存不足，减少 GRAPHS、建新 TABLE。当前发送工作区只做 CPU 几何、源码与报告流程验证；Thor 时延、显存、数值与任务精度以本机输出为准。
