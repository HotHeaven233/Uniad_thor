# Thor Backbone：离线 capture、在线配对测试、离线绘图

安装位置为 /home/uestc/uniad/tools/test/backbone_graph。依赖之前安装的 100 点随机面积实验 tools/test/backbone_area 和 Thor 仓库的 tools/test/figure3_thor。使用原虚拟环境、nuScenes 验证集与 Stage 2 权重；CONFIG 和 CHECKPOINT 可覆盖默认路径。

## 三步运行

```bash
cd /home/uestc/uniad
source /home/uestc/.venvs/uniad/bin/activate
P=tools/test/backbone_graph
SEED=3260233994
RUN="work_dirs/Thor_Backbone_Graph_${SEED}/$(date +%Y%m%d_%H%M%S)"
python "$P/offline_capture.py" --seed "$SEED" --run-dir "$RUN"
python "$P/online_test.py" --run-dir "$RUN"
python "$P/plot_compare.py" --run-dir "$RUN"
cat "$RUN/summary.json"
```

每次 capture 使用新目录。可以在同一终端执行三步；如果换终端，重新激活环境，并把 RUN 设为第一步输出的目录。第一步返回 READY 时，后台进程已完成模型加载、CUDA Graph 捕获、首播和校验。第二步使用磁盘 START 信号唤醒同一进程；等待信号、读文件和 capture 都在在线计时范围外。Graph 的静态张量与模型在该进程的 CUDA 上下文中存活。进程退出或设备重启后需重新 capture。在线测试完成后自动释放 GPU。第三步只读 CSV 和 JSON，同一运行目录可以反复重绘。完整日志在 worker.log；测试中可从另一终端执行 `tail -f "$RUN/worker.log"`。

默认 READY 后可等待 60 分钟，可用 --idle-minutes 调整。取消尚未开始的在线测试并释放显存：`python "$P/online_test.py" --run-dir "$RUN" --stop`。如果某个形状的自定义算子不支持 capture、特征校验失败或显存不足，查看 worker.log 中最后的形状和异常；本次数据不会进入完成的对比图。显存不足时可在新目录先测较少形状，例如在离线命令后增加 --small-shapes 4 --large-shapes 2。

## 形状及原论文对照

按种子查找原单种子目录、data_source.txt 指向的目录、此前二十组批次的 seeds20_* 与旧 full_* 目录。也可在离线命令追加 --baseline /绝对路径/含raw.csv的原始结果目录。使用原来的 100 种形状以及相同 nuScenes scene、warmup 和 measured 帧（按 token 校验）。原始测量点作为灰点，供跨运行对照；加速比仅用本轮同设备、同协议的配对测量。

默认用历史 Eager 的 floor-linear 拐点划分小面积，可用 --small-max-px 200000 显式指定。未找到历史数据时使用原脚本的种子生成 100 个形状和默认 3 个场景，并用预处理图像面积的 25% 划定小面积。该比例仅定义工作负载。

在两个区域中按面积排序、均匀取最多 12 个小形状和 4 个大形状，同一组测 Eager 和 Graph。每个精确 H×W 有一个独立 Graph 和静态缓存，不按面积近似匹配形状，也不混用图内存池。--all-shapes 可捕获全部 100 个形状，显存占用可能显著上升。默认每个场景每种形状每个模式重复 2 次；配对顺序在相邻两次重复中反转，可用 --repeats 调整。

## 执行和计时边界

离线在侧流预热对应的 B=1 ResNet+FPN；CUDA Graph 只捕获这两个模块。固定输入/输出张量、Graph 和模型实例一起保留。每个形状用两个输入逐层比较 Replay 与 Eager 的 4 层 FPN 特征，校验阈值 rtol=1e-3、atol=1e-4。capture.csv 分列预热、捕获/实例化区间、首次 replay 时间、含数值校验的准备时间和显存保留量。首次 replay 单列也覆盖可能的延迟初始化。

在线通过完整 UniAD forward 执行相同数据。两臂在相同测量帧前分别重置时序状态、重放相同的历史帧；六相机均以 B=1 执行。两臂用相同位置裁剪并生成连续输入。Eager 的 CUDA Event 从模块调用前到 FPN 完成；Graph 从复制连续裁剪到静态输入前，到 replay 完成为止。两臂都用两个 Event，不在模块内 synchronize。回填在模块计时之外、整帧计时之内；每相机静态特征在同一 stream 上回填后才被下一次 replay 重用。当前流 Event 跨度可能含主机提交产生的 GPU 空闲。CPU 计时反映提交区间，可含运行时等待；整帧 wall time 在 forward 完成后同步，不含数据加载。同步为了模块计时而增加的阶段内屏障会改变结果，因此不采用。

## 产物与解读

- plan.json：seed、原始样本来源、形状和场景、划分阈值、配置/权重路径、设备与功耗配置查询。
- capture.csv：每形状离线成本与数值验证；camera.csv：逐相机 Event 区间、CPU enqueue 时间；frames.csv：每个完整推理的同步时延。没有测试到的结果不插补。
- backbone_graph_compare.png：上图为 ResNet+FPN 的同轮 Eager、Graph（含输入 copy）散点和各自的 floor-linear 全点拟合。绿色区域标出小面积；有历史数据时灰点为之前的 Eager 实测。下图为逐帧逐相机配对计算的 Eager/Graph 倍数，点为该形状的中位数，竖线为 P10–P90。参考线为 1 倍，低于 1 倍表示该形状变慢。
- shapes.csv：每种形状的模块时延、配对增益、CPU 提交时延、整帧 wall time 和估计回收帧数。回收帧数 = 含校验的该形状准备时间 / 同形状每帧配对节省的时延，向上取整；整帧未节省时为空。该估算假设该形状可持续复用，未计整模型加载等进程启动成本。
- summary.json：小面积变快的形状数、等形状权重的配对速度比、CPU enqueue 与整帧差、拟合平台参数。小面积实际点和胜出个数可避免单凭拟合拐点判断效果。均值/中位数本身不能证明所有平台时延都来自 kernel launch；要做微观归因可另采 CPU/CUDA kernel 时间线。
