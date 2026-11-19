# TD-MPC2 机械臂推杯入位

在 Meta-World Coffee Push V3 中，让 Sawyer 机械臂把杯子推到咖啡机附近的目标区域，并分析推过头、倾倒和到位后停留不稳的问题。

## 可视化展示

[![混合控制推杯入位完整过程](tdmpc2-reacher-lab/demos/hybrid_scene210/recording/demo.gif)](tdmpc2-reacher-lab/demos/hybrid_scene210/recording/hybrid_demo.mp4)

**[观看完整 MP4](tdmpc2-reacher-lab/demos/hybrid_scene210/recording/hybrid_demo.mp4)** · [控制过程与复现说明](tdmpc2-reacher-lab/demos/hybrid_scene210/README.md) · [逐步轨迹](tdmpc2-reacher-lab/demos/hybrid_scene210/recording/trajectory.csv) · [指标 JSON](tdmpc2-reacher-lab/demos/hybrid_scene210/recording/summary.json)

这段演示使用 **25 万步权重、场景 210**。前 40 步使用受约束的 TD-MPC2 接近动作，后 460 步主要由显式位置参考、减速和撤离规则控制。**它展示的是混合控制效果，不能作为纯 TD-MPC2 成功率或泛化能力的证明。**

| 演示指标 | 实测结果 |
| --- | ---: |
| 全程最大杯体倾角 | **2.13°** |
| 最终水平误差 | **1.74 cm** |
| 最终杯体倾角 | 0.061° |
| 回合末尾连续稳定 | **233 步，约 2.91 s 仿真时间** |
| 入目标区域后离开次数 | 0 |
| 完整录像 | 501 帧，含初始帧及 500 个控制步 |

GIF 从同一段真实仿真录像按固定间隔抽帧，MP4 保留全部控制帧；视频为约半速播放。控制规则和判据见[演示说明](tdmpc2-reacher-lab/demos/hybrid_scene210/README.md)。

<details>
<summary>展开查看推杯关键帧</summary>

![接近、推杯、撤离和保持](tdmpc2-reacher-lab/demos/hybrid_scene210/recording/preview.png)

</details>

## 项目内容与技术路线

本项目以固定提交的官方 TD-MPC2 为算法基础，实现新版 Meta-World 接口、在线训练、本地日志、权重校验、严格停稳评测和仿真录像。模型读取低维状态，图像用于展示和诊断。

| 部分 | 实现与范围 |
| --- | --- |
| 场景 | Meta-World 自带 Sawyer 单臂、桌面、咖啡杯和咖啡机；单任务仿真 |
| 核心算法 | 官方 TD-MPC2 模型、损失和规划器，上游固定为 `332f19e4aba4bffe2dc736f45ea7f7bdc585903a` |
| 观测与动作 | 原始基线 39 维状态；最终版 54 维，增加杯体速度、TCP 速度、上一动作和目标方向；4 维归一化 XYZ 增量及夹爪动作 |
| 训练改进 | 直立推进奖励、杯后接近奖励、近目标速度包络和低速入位奖励 |
| 评测 | 原始成功率、严格入位、末尾连续停稳、距离、速度、倾角及侧倒；逐步 CSV 和录像 |
| 混合控制演示 | 单独加入接触位置参考、动作限幅、倾斜反馈保护、到位后撤离，与纯模型结果分开记录 |

真机、视觉定位、语言指令和摩擦随机化属于后续扩展，当前报告不包含这些结果。

## 改进过程与纯模型结果

1. **原始基线**：接通 Coffee Push V3 与官方 TD-MPC2，完成 30 万步训练、权重保存和评测。
2. **失败分析**：结合轨迹、倾角和速度发现，原始成功标记可能包含倾倒、抬杯或短暂经过目标的情况。
3. **训练信号改进**：从早期稳定惩罚、直立推进，发展到杯后接近与近目标减速，避免惩罚过强导致不推杯。
4. **完整重训**：最终版从头训练 30 万步，按严格停稳等验证指标选择 `best.pt`，同时保留 `final.pt`。
5. **演示控制改进**：纯模型回放中途仍有明显倾斜，加入规则得到首页混合控制视频，该效果不回填到纯模型成功率。

最终训练完成 **300,000 环境步、300,000 次更新、600 个回合**，耗时约 **3 小时 29 分**。下表来自同一轮训练、相同的 10 个固定验证场景（201–210），均为 **512 个 MPC 候选、无动作规则覆盖**：

| 检查点 | 原始任务最终成功 | 曾严格入位 | 末尾严格停稳 | 平均最终水平误差 |
| --- | ---: | ---: | ---: | ---: |
| 250,000 步 `best.pt` | 3/10 | 1/10 | **1/10** | 14.33 cm |
| 300,000 步 `final.pt` | **4/10** | **3/10** | 0/10 | **9.29 cm** |

严格停稳要求最后连续 50 步同时满足：水平误差 ≤2.5 cm、高度偏差 ≤1.5 cm、杯体倾角 ≤15°、滤波线速度 ≤0.03 m/s、滤波角速度 ≤0.5 rad/s。验证规模较小，训练种子为 1；这些数字不代表独立测试集或跨种子表现。

**完整改进过程、历史对照、奖励公式和局限见[最终实验报告](tdmpc2-reacher-lab/FINAL_REPORT.md)。**

## Ubuntu 复现

### 获取项目与环境安装

```bash
mkdir -p ~/projects
cd ~/projects
git clone https://github.com/Huangyi127/TD-MPC2-.git tdmpc2-workspace
cd tdmpc2-workspace/tdmpc2-reacher-lab

conda create -n coffee-tdmpc2 --override-channels -c conda-forge python=3.11 pip -y
conda activate coffee-tdmpc2
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements-train.txt --index-url https://pypi.org/simple
python -m pip check
python -c "import torch; print(torch.__version__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
python scripts/bootstrap_upstream.py
```

已有可用环境时可跳过安装。关键版本：Meta-World 3.1.1、MuJoCo 3.3.0、Gymnasium 1.1.1、TensorDict 0.8.3、TorchRL 0.8.1。Linux 默认使用 EGL，训练和学习模型推理需要 NVIDIA CUDA。私有仓库需使用有权限的 GitHub 账号认证。

### 短测、完整训练与评测

```bash
bash scripts/run_stable_ubuntu.sh retrain-smoke --run approach_settle_smoke_s1
bash scripts/run_stable_ubuntu.sh retrain --run approach_settle_300k_s1 --seed 1
python scripts/evaluate.py --run approach_settle_300k_s1 --best --modes mpc --episodes 20 --seed-start 5001
```

短测验证参数更新、保存和闭环评测，不衡量任务是否学会。完整训练配置为 [`approach_settle_300k.yaml`](tdmpc2-reacher-lab/configs/approach_settle_300k.yaml)，模型规格 5M，batch size 128、MPC 规划长度 5。运行名称需唯一，程序拒绝覆盖同名实验。

### 复现首页演示

使用发布的 **25 万步 `best.pt`** 及匹配的 `best.json`，放入运行目录的 `checkpoints/`，并保留匹配的 `settings.json`。[设置快照](tdmpc2-reacher-lab/demos/hybrid_scene210/recording/settings.json)与[权重元数据](tdmpc2-reacher-lab/demos/hybrid_scene210/recording/checkpoint_metadata.json)已随视频保存。

```bash
python -u scripts/export_hybrid_demo.py --run approach_settle_300k_s1 --seed 210 --height 0.025 --cap 0.15 --video --output "$HOME/coffee_hybrid_demo_$(date +%Y%m%d_%H%M%S)"
```

输出包括带控制阶段标注的 MP4、逐步轨迹和 `summary.json`。参数解释和详细步骤见[演示复现说明](tdmpc2-reacher-lab/demos/hybrid_scene210/README.md)。

## 权重、日志与目录结构

**[GitHub Release：训练权重与日志](https://github.com/Huangyi127/TD-MPC2-/releases/tag/coffee-push-approach-settle-300k)** 提供 `best.pt`、`final.pt`、全量检查点包、训练日志和 SHA-256 校验文件。权重用于评测，不包含完整优化器与经验回放状态。

```text
README.md                              # 统一项目首页
 tdmpc2-reacher-lab/
 ├── FINAL_REPORT.md                    # 改进过程与完整实验结果
 ├── coffee_lab/                        # 环境、奖励、训练、评测与稳定判据
 ├── configs/                          # 原始基线和各版改进配置
 ├── scripts/                          # 源码准备、训练、评测、绘图和演示导出
 ├── demos/hybrid_scene210/             # 演示说明、GIF、MP4、轨迹与指标
 ├── docs/                             # 操作指南、执行计划和历史设计归档
 ├── tests/                            # 训练与环境契约检查
 ├── requirements-train.txt
 └── upstream.json                     # 固定的官方源码提交
```

`external/` 上游源码和 `runs/` 本地实验产物不进入 Git；训练权重通过 Release 发布，精选演示单独保留在 `demos/`。

## 文档导航

- [最终实验报告：改进过程、结果与完整复现](tdmpc2-reacher-lab/FINAL_REPORT.md)
- [混合控制演示：控制规则、逐步指标和局限](tdmpc2-reacher-lab/demos/hybrid_scene210/README.md)
- [训练入门：原始基线与环境排错](tdmpc2-reacher-lab/docs/训练入门.md)
- [Windows / Ubuntu Git 同步指南](tdmpc2-reacher-lab/docs/git_sync.md)
- [详细执行计划](tdmpc2-reacher-lab/docs/执行计划.md)
- [早期项目设计归档](tdmpc2-reacher-lab/docs/项目设计归档.md)：保留最初目标、设备安排和实验规划；旧命令及待实现内容以最终报告为准。

算法来源：[官方 TD-MPC2](https://github.com/nicklashansen/tdmpc2)；仿真环境：[Meta-World](https://github.com/Farama-Foundation/Metaworld)。第三方源码保留各自许可证。
