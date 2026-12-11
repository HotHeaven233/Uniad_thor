# Thor 单相机 ResNet + FPN 面积实验（100 点版）

适配 HotHeaven233/Uniad_thor 的 thor-deploy 提交 8656229。在已有仓库根目录解压，使用仓库中的 tools/test/figure3_thor/profile_figure3_thor.py 以及原环境、nuScenes 验证集和 Stage 2 权重。此包更新同名实验文件。

```bash
cd /home/uestc/uniad
source /home/uestc/.venvs/uniad/bin/activate
bash tools/test/run_backbone_area.sh smoke
RUN="work_dirs/backbone_area_all/full_$(date +%Y%m%d_%H%M%S)"
OUT_DIR="$RUN" bash tools/test/run_backbone_area.sh full
cat "$RUN/summary.txt"
```

## 随机化和计时

默认每次运行生成新随机种子，记录在 manifest.json。命令末尾传 `--seed 17` 可以复现选样。full 从验证集随机选 3 个场景，100 个形状共用这些场景以便比较；各场景使用固定的连续预热和测量帧。按实际图像尺寸枚举宽高均是 32 倍数且至少 64 像素的可用裁剪。将可行的不同面积排序并等数量分成 100 层，在每层随机选一个面积，再从具有该面积的候选宽高组合中随机选一个。每次重复和每个场景打乱形状执行顺序。传入的实际面积包含数据预处理留下的 padding。

每种形状在每个场景执行 2 次重复；每次先重置时序状态，跑 2 个热身 forward，再跑 1 个测量 forward。默认正式运行共 600 个测量 forward 和 1200 个热身 forward，得到 3600 条单相机计时。每个形状的图上点取 36 个单相机调用时延的中位数。smoke 默认 8 个形状、1 个场景、1 次重复和 1 帧热身。

裁剪在真实 UniAD 推理的 extract_img_feat 内执行，实际调用 ResNet 和 FPN，再将裁剪特征回填至原尺度，继续 BEV 和下游推理。测量使用同一 CUDA 流的 Event，在整帧 forward 结束同步后读取；CNN 区间排除裁剪、回填，可能包含 CPU 提交间隙。raw.csv 保留计时明细，报告使用 resnet_fpn_ms。

## 图与拟合

area_latency.png 是唯一图像。横轴为实际面积（百万像素），纵轴为单相机 ResNet + FPN 时延中位数（ms）。点旁的约简整数标注和侧边色条都表示 W:H；例如 16:9 表示宽大于高。shapes.csv 给出原始宽高、像素面积、精确比例和样本数。颜色按 log2(W/H) 等距映射，色条标明原始比值。

曲线为 T = floor + slope × max(0, A − knee)，A 以 MPix 表示。所有形状等权参与同一次最小二乘拟合；拟合输出为 floor（ms）、knee（pixels）、slope（ms/MPix）和全样本描述性 R²、RMSE，保存在 fit.json 及 summary.txt。此图展示工作负载特征，不提供留出预测或任务精度。不同面积各选一个形状，故图上颜色只展示比例，不能单独估计固定面积下宽高比的影响。

默认配置 projects/configs/stage2_e2e/base_e2e_tf32.py，权重 ckpts/uniad_base_e2e.pth，可用 CONFIG 和 CHECKPOINT 覆盖。全套默认设置可由 --shapes、--scenes、--repeats、--frames-per-scene、--warmup、--seed 覆盖。新采集需新目录；结果目录默认 work_dirs/backbone_area_all/。重复绘图无需重跑模型：

```bash
bash tools/test/run_backbone_area.sh report "$RUN"
# 用同一个图名重新输出，仅用颜色显示宽高比
bash tools/test/run_backbone_area.sh report "$RUN" --color-only
# 将旧版数据按新图式重绘至独立目录；图的点数仍是旧版实际测得的形状数
bash tools/test/run_backbone_area.sh report work_dirs/backbone_area/full_20261128_003542 --output-dir work_dirs/backbone_area_all/old_replot
```
