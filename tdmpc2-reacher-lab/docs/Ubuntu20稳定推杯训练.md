# Ubuntu 20.04：减少推过头与到位后滑走

更新：2026-11-08。入口 `scripts/train_stable.py`，配置 `configs/stable.yaml`。

## 这次要解决什么

已保存的旧基线验证日志显示：250,000 步时，5 个验证场景的“曾经成功率”为 0.8、“最终成功率”为 0；275,000 步时最终成功率为 0.8，300,000 步又降到 0.2。这说明“曾到过目标”不能作为稳定入位的验收条件，最后权重也不一定最好。5 个场景的统计噪声很大，这些数字不能作为泛化成绩。

本版是原始任务的**稳定放置变体**，并非官方基准原样复现。保留官方 TD-MPC2 网络、损失、优化器和规划算法，调整可观测状态、训练奖励、规划长度、评测与权重选择。代码不在目标附近强制清零动作、不吸附杯子，也不在第一次成功时提前结束回合。

## 修改对应关系

| 问题 | 实现 | 如何检查 |
| --- | --- | --- |
| 高速穿过目标区域 | 近目标速度代价；只有低速才能得到每步停留奖励 | `final_speed_mps`、速度轨迹 |
| 推过头 | 记录沿初始推杯方向超出目标平面的距离，超出目标半径后增加代价 | `max_overshoot_m`、XY 轨迹 |
| 到位后继续推或滑走 | 每步稳定奖励，整回合不提前终止；最终连续稳定 50 步才算严格成功 | `stable_success_final`、`goal_exits` |
| 杯子倾倒或被抬起 | 姿态/高度代价，严格成功包含姿态/高度条件 | `final_tilt_deg`、轨迹 `height_error_m` |
| 动作来回抖动 | 小幅动作幅值与动作变化代价 | 轨迹 `action_0..3`、`reward_smoothness` |
| 控制器不知道当前速度 | 39 维原状态增加杯子线/角速度、TCP 速度、上一步动作与初始推杯方向，共 54 维 | `agent_config.json` 的 `obs_shape` |
| 训练后期退化 | 每次验证按严格稳定指标选择 `best.pt`；仍保存 `final.pt` | `best_validation.json` |

稳定单步条件同时满足：XY 误差 ≤ 2.5 cm、杯子高度相对该回合初始高度变化 ≤ 1.5 cm、倾角 ≤ 15°、线速度 ≤ 3 cm/s、角速度 ≤ 0.5 rad/s。末尾连续 50 步满足才是 `stable_success_final=1`。当前实测控制周期 0.0125 秒，因此 50 步约为 **0.625 秒仿真时间**，不是 50 秒。若希望连续 1 秒，在新实验配置中将 `hold_steps` 改成 80；该参数定义统计口径，不会自动改变训练奖励的逐步稳定判定。

稳定奖励按物理状态逐步计算，无“阶段切换”。默认配方为：

```text
0.15 × 原始奖励
+ 10 × (上一步XY距离 - 当前XY距离)
+ exp(-0.5 × (XY距离 / 0.06)^2)
+ 3 × 单步严格稳定指示
- 近目标速度、超目标、倾角、高度、动作幅值、动作变化代价
```

各项系数见 `configs/stable.yaml`；精确公式见 `coffee_lab/stability.py`。距离单位为米、速度为米/秒、角速度为弧度/秒。先用相邻控制时刻的真实杯子位置/旋转变化除以真实仿真时间差，再使用时间常数 0.05 秒的指数低通滤波，作为输入、奖励及稳定判据中的速度；不是按录像帧率估计。滤波更新 `alpha = 1-exp(-dt/0.05)`，滤波状态包含在模型观测里，每次 reset 清零。角速度由相对旋转向量计算，避免欧拉角跨越问题。

同时记录未滤波的控制步速度 `cup_control_speed_mps` / `cup_control_angular_speed_radps`，以及 MuJoCo `mj_objectVelocity` 瞬时速度 `cup_instant_speed_mps` / `cup_instant_angular_speed_radps`，方便审查平滑是否掩盖真实抖动。实测静置杯子的接触求解器瞬时速度会明显抖动，细小的高频摆动也会放大单步角速度，直接使用这些读数会误判静止失败；滤波不修改仿真状态或机器人动作。

这是控制周期尺度的平均运动判据，不能证明两个控制时刻之间完全没有微振动。原始任务 `success` 与 `original_reward` 同时保留，不把更严格指标冒充官方成功率。

## 1. Ubuntu 20.04 准备

在你真正用于训练的 Ubuntu 20.04 打开项目目录。WSL Ubuntu-24.04 和 Ubuntu 20.04 是两个系统，Python 环境需要分别准备；不要直接复制另一个系统的整个虚拟环境。项目代码可以通过 Git 或干净的源码压缩包同步。

若使用已有 Git 仓库，先保存本地修改，再 `git pull --ff-only`；遇到冲突不要使用强制重置。也可以将随本次交付生成的 `coffee_push_stable_ubuntu_20261108.zip` 复制到 Ubuntu 20.04，解压到新目录直接运行，不覆盖旧项目。压缩包不包含虚拟环境、上游源码或训练结果；首次执行 `bootstrap_upstream.py` 仍需要 Git 和网络。非 Git 项目也会在训练 manifest 中记录实际源码哈希。

已有 `coffee-tdmpc2` Conda 环境时：

```bash
cd ~/projects/tdmpc2-workspace/tdmpc2-reacher-lab
conda activate coffee-tdmpc2
python --version
which python
nvidia-smi
```

上方目录名要以你机器实际位置为准；原先名为 `tdmpc2-workspace0` 就使用该名字。推荐 Python 3.11；不能使用 Ubuntu 20.04 自带的 Python 3.8。若还没有项目环境且已安装 Conda：

```bash
conda create -n coffee-tdmpc2 python=3.11 pip -y
conda activate coffee-tdmpc2
```

若你使用的是 venv，则激活相应环境，例如当前 WSL 24.04 已有的环境：

```bash
source ~/venvs/coffee-tdmpc2/bin/activate
```

只需使用其中一种环境方式。首次安装或版本不一致时安装固定依赖；已有正确环境可先 `pip check`，不必重复安装：

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements-train.txt --index-url https://pypi.org/simple
python -m pip check
python scripts/bootstrap_upstream.py
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

保留现有 NVIDIA 驱动；WSL 使用 Windows 提供的 GPU 驱动。训练脚本遇到错误依赖、未启用 CUDA 或上游源码版本不符会明确停止。

## 2. 先跑场景与 4,000 步短训练

```bash
bash scripts/run_stable_ubuntu.sh check --steps 200
bash scripts/run_stable_ubuntu.sh smoke --run stable_smoke01
```

短训练用途是检查真实模型更新、CSV、权重、评测与 EGL 渲染，不用于衡量最终成功率。前 2,500 步是随机探索，短训练只进行 20 次预热更新；正式配置恢复 2,500 次预热更新。运行目录已存在时换一个 `--run` 名称，脚本不会覆盖旧实验。

完成后查看 `runs/stable_smoke01/status.json`，应为 `completed` 且 `updates > 0`。在项目目录可运行：

```bash
python -m unittest discover -s tests -v
```

## 3. 正式训练：先跑一个种子

```bash
bash scripts/run_stable_ubuntu.sh train --run stable_s1 --seed 1
```

默认 300,000 环境步、5M 模型、batch 128、规划 horizon 5、500 步/回合；每 10,000 步用 10 个固定验证场景评测并存权重。减少 batch 用于给 8GB 显卡留出空间；没有设置 `torch.compile`，避免首次编译开销。horizon 从原基线 3 提高到 5，是增强短期运动预测的试验选择，并非充分解决过冲的保证。

旧 4060 基线 30 万步用时约 4.72 小时，但本版增加规划长度和验证数量，不能直接沿用旧耗时。先观察 10,000–20,000 步的实际耗时，再决定是否继续完整预算；不要仅凭短训练零成功就认定配置失败。若需要先做小预算试验，可以新运行 `--steps 30000 --run stable_pilot30k`，它也不能代表最终收敛表现。

输出目录：

```text
runs/stable_s1/
  settings.json / agent_config.json / manifest.json
  progress.csv / train_episodes.csv / validation.csv
  best_validation.json
  checkpoints/best.pt + best.json
  checkpoints/final.pt + final.json
  validation/step_XXXXXXXX/episodes.csv + 每场景轨迹CSV
```

`best.pt` 按“验证最终稳定成功率 → 末尾稳定占比 → 原生最终成功率 → 最终距离”排序选择。测试场景不参与选择。未完成随机探索前的评测不会被保存为最佳权重。权重文件仍是评测用模型参数，不包含优化器与回放，不能当作完整断点续训。

**从头训练此版本。** 原来 39 维模型与新的 54 维状态不兼容；奖励定义也变了。不要把旧 `final.pt` 直接加载进新版训练。旧实验仍可由评测脚本读取自己的 `settings.json` 和配置，默认保持 39 维原始输入及原奖励。

## 4. 独立测试、视频与曲线

首先对最佳验证权重跑 20 个未参与验证的场景：

```bash
bash scripts/run_stable_ubuntu.sh eval --run stable_s1 --best --episodes 20 --seed-start 1001 --modes mpc
```

再导出 3 个场景视频，避免一次录制大量视频：

```bash
bash scripts/run_stable_ubuntu.sh eval --run stable_s1 --best --episodes 3 --seed-start 1001 --modes mpc --video
bash scripts/run_stable_ubuntu.sh plot --run stable_s1
```

结果在 `runs/stable_s1/evaluation/<时间>/`，训练图在 `figures/learning_curve.png` 与 `figures/placement_metrics.png`。将脚本打印的真实轨迹路径传给下面命令，可画 XY 路径、速度、目标距离与稳定状态：

```bash
python scripts/plot_placement.py runs/stable_s1/evaluation/<实际时间>/mpc/mpc_scene_1001_trajectory.csv
```

请替换 `<实际时间>` 后再执行。当前 Ubuntu EGL 渲染实测画面上下颠倒，因此 Bash 入口默认 `COFFEE_VIDEO_FLIP_VERTICAL=1`，只翻转输出画面。若你的渲染后端本来朝向正常，可使用 `COFFEE_VIDEO_FLIP_VERTICAL=0 bash scripts/run_stable_ubuntu.sh eval ...` 覆盖该选项。直接调用 Python 入口时，按需显式设置这一环境变量；不要修改物理坐标。

重点对照 `stable_success_final`、`max_overshoot_m`、`goal_exits` 与 `final_speed_mps`。`stable_success_any=1` 但 `stable_success_final=0` 代表曾稳定、后来又离开。奖励总分因定义变化不能直接与旧任务比较；位置、速度、稳定成功等物理指标可以比较。

## 5. 做一个能写入简历的对照实验

先完成稳定版种子 1。如果效果可见，再运行同预算对照：

```bash
bash scripts/run_stable_ubuntu.sh control --run original_control_s1 --seed 1
bash scripts/run_stable_ubuntu.sh eval --run original_control_s1 --best --episodes 20 --seed-start 1001 --modes mpc
```

`stable_control.yaml` 与稳定版保持同一状态输入、规划器、训练预算和验证方式，仅将奖励恢复为原奖励，避免同时改变输入与奖励造成归因混乱。已有旧基线只适合作为补充参照。资源允许时补种子 2、3，使用相同独立测试场景，报告均值/波动与成功、失败视频。

若没有明显改善：先查看轨迹与奖励分项；从未接近杯子时检查动作/高度代价是否过强，到目标前停住时减小 `speed_weight`，能到位但快速离开时检查 `hold_weight` 与 `overshoot_weight`。一次只改一组参数并新建运行名，不要在运行中改配置；本版是可检验的训练假设，尚不能预先宣称已经解决所有过冲与稳定问题。

这里的“稳定”是上述杯子位姿与运动条件，并未额外要求夹爪完全脱离杯子。若录像中出现夹持、支撑或搬运，要如实展示；不能据此宣称已经学会无接触停放或真机部署。
