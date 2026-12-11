# Thor 上的 ResNet + FPN 随机形状配对实验

在 UniAD 仓库根目录运行。复用已安装的 tools/test/backbone_area/collect.py、report.py 以及仓库原有的模型和场景加载代码。CONFIG 和 CHECKPOINT 可覆盖之前使用的模型路径。

```bash
P=tools/test/backbone_area_graph100
SEED=3260233994
RUN="work_dirs/Thor_Backbone_AreaGraph100_${SEED}"
python "$P/generate_data.py" --run-dir "$RUN" --seed "$SEED"
python "$P/plot_results.py" --run-dir "$RUN"
```

--seed 控制场景、测量顺序和默认形状种子。只改变 --shape-seed 即可保留场景重新抽形状。省略两项时使用新的随机种子。两个有效种子和所有形状均在 plan.json 中。默认保留 0.5 ≤ W/H ≤ 2.0，可用 --min-aspect 和 --max-aspect 调整。先枚举真实输入边界内 32 对齐且两边至少 64 像素的形状，过滤宽高比，将不同的可行面积按大小排序后按数量分为 100 档，每档随机取一个面积，再随机选择该面积的合法形状。每次恰好 100 个实际面积。筛选只用几何条件，所有测得的点都进入拟合。

generate_data.py 先在常驻进程中逐形状预热、capture、验证，再触发在线配对测试。每个形状保留独立的 Graph 和静态输入输出缓冲，需能够同时驻留。运行中可查看 worker.log 和 capture.csv 的显存记录。也可手动分阶段执行，替代 generate_data.py：

```bash
python "$P/offline_capture.py" --run-dir "$RUN" --seed "$SEED"
python "$P/online_test.py" --run-dir "$RUN"
```

独立 capture 要使用新目录，在 READY 后 60 分钟内启动在线测试。Graph 在同一工作进程内重放。在线阶段只查找已捕获的准确形状。计时区间位于真实 forward 的 extract_img_feat，Eager 为单相机的 ResNet + FPN，Graph 为复制到静态输入加 replay。裁剪、FPN 输出写回和其余模型计算在这个区间外。每个形状的两种模式测同一组场景、帧和相机。默认 3 个场景 × 2 个重复 × 6 个相机，每种模式每形状 36 条相机记录。完整帧墙钟耗时另存于 frames.csv。

已完成的目录可直接仅绘图，也可以用相同参数调用 generate_data.py 校验并复用。backbone_eager_area.png 和 backbone_cudagraph_area.png 分别展示 Eager 和 CUDA Graph 的 100 点实测时延与各自的 Floor_linear 拟合，两图坐标范围和 W/H 色标相同。上一版 backbone_graph_random 产生的完整 100 形状配对数据可直接通过 --run-dir 指定并重绘。backbone_graph_compare.png 上图连接同形状的两种时延中位数，下图显示逐条配对加速比的中位数和第 10 至 90 百分位；阴影表示本轮 Eager 拟合拐点以下的面积。shapes.csv 保留高宽、面积、比值和实测汇总，summary.json 给出拟合参数和小面积汇总。
