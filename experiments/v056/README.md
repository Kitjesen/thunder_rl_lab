# Thunder V5 · 机身高度训练 v0.5.6

这份独立快照保留本次 Newton 仿真使用的源码。训练批次为 `v056_wheel_1222_004650`，基础策略固定为 v0.4.5 m3251。训练 150 轮，每轮 1,024 个环境各采样 24 步。未更换基准或部署到真机。

## 训练目标趋势

![跨版本训练误差折线图](reports/training.png)

[训练均值与来源](reports/training.csv)记录 12 次训练各自最后 10 轮的算术均值。高度字段以米保存，图中换算成毫米。P95 曲线取各轮 P95 的均值。v0.4.5 使用横移续训记录，v0.5.2c 使用候选组。v0.4.7、v0.4.8、v0.4.8b 的日志未到计划轮数。各版本的采样难度与训练预算有差异，不能按这张图选出最佳策略。

## 六项目标与停车

![固定场景分项折线图](reports/goals.png)

[分批测量值和样本量](reports/goals.csv)来自 v053 至 v056 的六组复测。每批同时保留 m3251 基准与当版末轮。图中首点采用 v056 同批基准，其后按版本取末轮。比较时应核对同批基准及负载分组。转向与横移起伏取 50 Hz 高度误差序列的第 775–894 帧及 1075–1194 帧，到顶取第 3225–3249 帧。对初始高度至少 32 cm 的 40 条轨迹分别求峰峰值，再取均值。仿真功率、滑移和起伏不能直接推算硬件温升、轮胎磨损和声压。

v0.5.6 m150 平地通过 36/64，低摩擦通过 11/64，侧坡通过 0/48。同批 v0.5.6 m0 分别通过 36、15 和 0 次。相对原始基准的改善不能全部归因于训练。双向延迟下还有 4 条 8 cm 低姿异常轨迹。

- [一页验证报告](reports/Thunder_V5_v0.5.6_六项目标与停车.pdf)
- [各模型速查](reports/各模型速查.csv) · [分负载对照](reports/v0.5.6_分负载对照.csv)
- [双向同姿态复核](reports/双向同姿态复核.csv) · [原地升降与转向](reports/原地升降收尾与转向.csv)

## 早期测试

![早期各版分组复测](reports/history.png)

[高度复测](reports/static.csv)选自 v050_eval 的 summary.csv。[历史停车复测](reports/early.csv)来自 history_ab_trials.csv 的 base__raw、a_120__raw、v052c_120__raw，各 96 条。历史协议与后续长停方案不同，分组绘制。

## 源码和运行条件

- [训练入口](train.py) 使用 [实验源码](lab/source) 和 [启动脚本](lab/scripts)。[制动策略](lab/source/thunder_lab3/training/wheel_guard.py) 与 [停车状态机](lab/source/thunder_lab3/tasks/bodyheight/mdp/parking_v053.py) 可在装有 PyTorch 的环境中分别运行 `python check_head.py` 和 `python check_state.py` 检查。两个检查文件由原 test 文件改名，避免主项目自动收集。
- [实验笔记](NOTES.md)保留原目录说明。快照内发布材料统一放在 reports，原脚本生成目录为 output。active.txt 记录验证批次。完整训练依赖 Isaac Lab、Newton、CUDA、同级 go2_rl_lab、v051 状态目录和 v050_eval/model_3251.pt。复测另依赖 v051 工具、v055 对照及本机原始轨迹。权重、缓存、日志、临时文件和原始轨迹未纳入快照。
- [验证脚本](verify_report.py) 与 [汇总脚本](overview.py) 供复核计算方式。报告来自该次本机试验，未重新训练。使用冻结模型时需同时加载 model_state_dict 和 stop_head_state。
