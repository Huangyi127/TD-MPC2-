# TD-MPC2 推杯入位：从原始基线到杯后接近、直立推进与近目标减速

本项目在 **MetaWorld `coffee-push-v3`** 中用 Sawyer 机械臂将杯子推到咖啡机下方。目标是让杯子到位后仍然直立、低速，并留在目标区。控制器读取低维状态；视频用于观察仿真与分析失败。项目使用固定版本的官方 TD-MPC2，任务适配、奖励、训练与评测由本仓库实现。

最终训练配置为 [`configs/approach_settle_300k.yaml`](configs/approach_settle_300k.yaml)。种子 1 的实验跑完 **300,000 环境步、300,000 次更新、600 个回合，耗时 12,571.61 秒（约 3 小时 29 分）**。在 10 个固定验证场景中，25 万步权重有 **1/10** 达到末尾严格停稳，30 万步权重有 **4/10** 达到原始任务最终成功、**3/10** 曾严格入位，但末尾严格停稳为 **0/10**。因此 25 万步 `best.pt` 适合展示停稳案例，30 万步 `final.pt` 用于展示最终模型的推准表现。新版相对原始权重的独立配对评测尚未给出结果。

## 1. 改进过程：从日志走到实现

| 阶段 | 实验发现 | 对最终版的影响 |
| --- | --- | --- |
| 原始基线 | 39 维状态、原始 MetaWorld 奖励。30 万步在验证场景 201–205 上最终成功 **1/5**；在场景 1001–1020 上为 **9/20**。 | 建立了能推杯的基线，但原始成功标记不能区分直立入位和侧倒后停在附近。 |
| 早期稳定奖励 | 加入速度、姿态等代价后，30 万步验证 **0/10** 成功。场景 206 的最终权重虽然让夹爪靠近，杯子轨迹却几乎与随机动作重合。 | 训练需要先产生有效接近与推进，不能只惩罚到位后的错误。 |
| 原始奖励对照，5 万步 | 使用和早期稳定版相同的 54 维状态及规划设置，只恢复原始奖励。10 个验证场景中原始最终成功 **1/10**，但严格入位 **0/10**、侧倒 **4/10**。例：207 最近水平误差 5.80 cm，最终倾角约 90°；209 明显侧偏并倒下。 | 用直立时的最近距离和侧倒率补足原始成功率，并设计方向相关的奖励。 |
| 直立推进版，5 万步 | 侧倒降到 **1/10**，但 **9/10** 的杯子全程水平移动不足 5 mm；平均直立最近距离 **17.67 cm**，原始奖励对照为 **16.01 cm**。另一次 2 万步运行已有 **5/10** 曾直立推近至少 1 cm，但只在 **2/10** 保住至少 1 cm 的进展。 | 继续加强倾倒惩罚可能只会让策略少推动；应把奖励前移到从杯后接近，并把暂时推近与持续入位分开测。两次不同运行不能读成同一学习曲线。 |
| 原始权重热启动微调 | 验证选出的 1 万步微调权重，在同一批 20 个独立场景上的最终成功从 **9/20 降至 4/20**。 | 保留原始权重作对照，不以少量验证场景上的改善替换模型。 |
| 只调整 MPC 搜索量 | 固定原始权重，从 512 改为 1024 候选。开发场景 2001–2020 最终成功 **2/20 → 6/20**；新场景 3001–3020 为 **3/20 → 6/20**，平均单步决策 **12.40 → 16.23 ms**。 | 1024 可作为评测预算；完整重训仍使用 512，避免混淆训练改动和推理算力。 |
| 到位后撤离 | 固定原始权重与 1024 候选，在 4001–4020 上加撤离规则，原始最终成功 **5/20 → 7/20**；末尾 50 步稳住且夹爪保持垂直间距 **0/20 → 5/20**。4005、4014 进区后每步均速度超限，4013 只有 1 步全部达标。 | 保留撤离作为独立的推理对照；最终模型用真实杯速训练近目标减速，原撤离阈值不因此放宽。 |
| 最终版完整重训 | 从头训练 30 万步，把杯后接近加到直立推进奖励上，并引入速度包络与低速入位奖励。 | 评估模型自身的推进、减速和停留能力；再单独测试规则能增加多少严格成功。 |

上述结果来自不同实验。只有明确标明同场景、同权重或只改一项参数的结果才能用于对应的配对比较；最终重训同时更改了状态、奖励和若干训练设置，不能把效果归因给某一个奖励项。

## 2. 最终版代码怎样工作

### 2.1 观测、动作和采样

| 项目 | 原始基线 | 最终版 |
| --- | --- | --- |
| 状态 | 39 维 MetaWorld 原始状态 | 54 维：原始状态 + 杯子线/角速度（6）+ 夹爪中心速度（3）+ 上一步动作（4）+ 回合初始水平目标方向（2） |
| 动作 | 4 维：归一化夹爪 XYZ 增量与夹爪开合 | 保持一致；训练时不额外限幅、不覆盖动作、不自动撤离 |
| 总预算 / 模型规格 | 300,000 环境步 / 5M | 同左 |
| 回合 / 回放 | 500 步 / 300,000 容量 | 同左 |
| 探索 / 预热 | 前 2,500 步随机采样，随后先做 2,500 次预热更新 | 同左；后续每个环境步更新一次 |
| Batch size / MPC 规划长度 | 256 / 3 | 128 / 5 |
| MPC 迭代 / 候选 / 精英 / 策略候选 | 6 / 512 / 64 / 24 | 同左 |
| 验证与保存 | 每 25,000 步验证，5 个场景；每 50,000 步存权重 | 每 10,000 步验证并保存；10 个场景（201–210）；另存 `best.pt` 与 `final.pt` |

环境每一步用相邻控制时刻的实际位置和相对旋转计算物体速度，再以 **0.05 秒**时间常数对杯子的线/角速度做低通。过滤后的杯速用于状态、训练奖励和训练验证的停稳指标。额外保留未滤波及瞬时速度供诊断，这些值不直接用于停稳判定。回放只收入完整回合；达到 500 步是时间截断，首次成功不会让回合提前结束。

### 2.2 奖励组成

最终版启用 `reward_mode: approach_settle`。实际继承链为 `approach_settle_300k.yaml → upright_50k.yaml → stable.yaml → baseline.yaml → smoke.yaml`；**继承 `stable.yaml` 的参数不等于执行早期的 `stable` 奖励函数**。实际奖励是 [直立推进项](coffee_lab/upright.py) 加 [接近、减速和停稳项](coffee_lab/approach_settle.py)：

| 项 | 实现要点 |
| --- | --- |
| 原始任务信号 | 直立时保留原始奖励；倾角从 15° 到 60° 时线性衰减，≥60° 时原始奖励权重为零。 |
| 方向推进与位置 | 取水平目标距离的改善量与初始推向目标轴误差的改善量的平均，乘权重 20；正向推进的奖励受直立权重限制。累计靠近超过 5 mm 后逐步给位置奖励（最大 1.25）。 |
| 侧偏与倾倒 | 偏离初始推向目标的直线超过 1.5 cm 才加横向代价（在额外 6 cm 达到上限 0.5）；倾斜代价上限为 0.65。满足严格位置、姿态和高度另给 0.5。 |
| 杯后接近 | 参考点位于杯体后方 5 cm、上方 2 cm。每一步固定该参考点比较夹爪前后距离，避免杯子自身移动被误算为夹爪接近。误差缩短才有正收益，权重 12，单步距离变化限在 ±2.5 cm；进入接近区或接近目标时该项减弱。 |
| 近目标减速 | 水平误差小于 8 cm 时，允许速度随距离从 25 cm/s 降至 2.5 cm 区域内的 6 cm/s。只对超出这个包络的实际杯体速度施加代价，上限为 0.65；这是奖励，不是动作限速。 |
| 低速入位 | 每个严格稳定的控制步给 0.75 奖励。连续 50 步用于统计回合停稳结果。 |

### 2.3 结果的判定口径

- **原始任务成功**（`success_any` / `success_final`）：直接使用环境返回的成功标记；分别统计回合中曾成功和最后一步成功。它不保证杯子直立。
- **严格入位**（`placed_any`）：回合中某一步同时满足水平误差 ≤2.5 cm、倾角 ≤15°、杯子高度相对初始值变化 ≤1.5 cm。
- **末尾严格停稳**（`stable_success_final`）：回合最后连续 50 步满足严格入位，且杯子线速度 ≤3 cm/s、角速度 ≤0.5 rad/s。控制周期为 0.0125 秒时，50 步约为 0.625 秒仿真时间。
- **直立最近距离 / 侧倒率**（`closest_upright_distance_xy_m` / `toppled_any`）：各场景在倾角 ≤15° 时的最近水平距离再取均值；任意时刻倾角达到 75° 的场景记为侧倒。
- **撤离对照**（`compare_mpc_retreat.py`）：其速度用最多四个控制步的位移差估计。达到位置、姿态、高度要求且杯速 ≤12 cm/s，连续 3 步才触发松爪和上抬。它的末段判据包含线速度；`strict_hold_hand_clear` 还要求夹爪在杯子上方至少 6 cm。该判据与训练验证的严格停稳**不是同一个指标**，不可混算。

## 3. 代码文件地图

| 文件 | 职责 |
| --- | --- |
| [`configs/approach_settle_300k.yaml`](configs/approach_settle_300k.yaml) / [短测配置](configs/approach_settle_smoke.yaml) | 完整训练与 192 步快速检查 |
| [`coffee_lab/config.py`](coffee_lab/config.py) | 解析继承配置并校验参数，加载固定上游默认配置 |
| [`coffee_lab/environment.py`](coffee_lab/environment.py) | MetaWorld 接口、54 维观测、物理量采集、奖励分项 |
| [`coffee_lab/upright.py`](coffee_lab/upright.py) / [`approach_settle.py`](coffee_lab/approach_settle.py) | 直立推进、侧偏和姿态项；杯后接近、减速和入位项 |
| [`coffee_lab/stability.py`](coffee_lab/stability.py) | 单步入位与稳定判据、回合级统计 |
| [`scripts/run_stable_ubuntu.sh`](scripts/run_stable_ubuntu.sh) / [`scripts/train.py`](scripts/train.py) / [`coffee_lab/training.py`](coffee_lab/training.py) | 启动训练、初始化模型与回放、采样更新、周期评测和检查点 |
| [`coffee_lab/evaluation.py`](coffee_lab/evaluation.py) / [`scripts/evaluate.py`](scripts/evaluate.py) / [`scripts/plot_results.py`](scripts/plot_results.py) | 单模型评测、录像与学习曲线 |
| [`scripts/compare_mpc_retreat.py`](scripts/compare_mpc_retreat.py) | 同一权重、同场景对比 MPC 和到位撤离，可选水平限幅对照 |
| [`scripts/export_best_demo.py`](scripts/export_best_demo.py) | 从最佳验证阶段选取严格成功案例，重放并检查 MP4 |
| [`scripts/bootstrap_upstream.py`](scripts/bootstrap_upstream.py) / [`upstream.json`](upstream.json) | 准备并校验官方源码提交 `332f19e4aba4bffe2dc736f45ea7f7bdc585903a` |

## 4. 最终训练结果展示

下表都来自**同一次重训**的 `validation.csv`，每次验证用相同的 10 个场景、512 候选、无撤离规则。距离为水平误差。

| 训练步数 | 原始最终成功 | 曾严格入位 | 末尾严格停稳 | 直立最近距离（均值） | 最终误差（均值） | 侧倒 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 1/10 | 1/10 | 0/10 | 9.68 cm | 11.63 cm | 5/10 |
| 50,000 | 1/10 | 0/10 | 0/10 | 12.08 cm | 20.28 cm | 10/10 |
| 150,000 | 3/10 | 1/10 | 0/10 | 11.40 cm | 12.49 cm | 5/10 |
| 240,000 | 1/10 | 2/10 | 0/10 | 9.20 cm | 16.34 cm | 4/10 |
| **250,000（`best.pt`）** | 3/10 | 1/10 | **1/10** | 7.72 cm | 14.33 cm | 3/10 |
| 280,000 | 4/10 | 1/10 | 0/10 | 10.94 cm | 11.84 cm | 5/10 |
| **300,000（`final.pt`）** | **4/10** | **3/10** | 0/10 | **6.32 cm** | **9.29 cm** | **1/10** |

最佳权重依次按**末尾严格停稳率、曾入位率、直立最近水平距离、侧倒率、最终三维距离**选取。25 万步是本次 30 个检查点中唯一在回合末尾有严格停稳案例的检查点，所以用于展示；30 万步的水平误差和侧倒更少，说明推近与维持到回合结束并未同时达到最佳。训练并非单调进步。

旧基线的 1/5 和新版的 4/10 来自不同验证集合，且都只是原始任务成功率；不能据此宣称成功率翻倍，也不能把旧模型加撤离的 5/20 写为新版重训成绩。

## 5. 在 Ubuntu 上复现

以下命令在仓库的 `tdmpc2-reacher-lab` 目录执行。历史 Ubuntu 训练使用 Python 3.11、PyTorch 2.7.1+cu118。若已经有正常工作的 `coffee-tdmpc2` 环境，可以跳过创建和安装；新环境可用：

```bash
conda create -n coffee-tdmpc2 --override-channels -c conda-forge python=3.11 pip -y
conda activate coffee-tdmpc2
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements-train.txt --index-url https://pypi.org/simple
python -m pip check
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0)); assert torch.cuda.is_available()"
```

关键依赖固定在 [`requirements-train.txt`](requirements-train.txt)：MetaWorld 3.1.1、MuJoCo 3.3.0、Gymnasium 1.1.1、TensorDict 0.8.3、TorchRL 0.8.1。默认使用 EGL；训练需要可用的 NVIDIA CUDA 环境。初次启动：

```bash
python scripts/bootstrap_upstream.py
bash scripts/run_stable_ubuntu.sh retrain-smoke --run approach_settle_smoke_s1
bash scripts/run_stable_ubuntu.sh retrain --run approach_settle_300k_s1 --seed 1
```

无法访问 GitHub 时，可把旧项目中已校验的 `external/tdmpc2` 完整复制过来（包含 `.git`），再运行 bootstrap 校验。短测应完成 192 步和 72 次更新，用于检查流程；它不衡量成功率。正式训练从头开始，不能把旧 39 维权重加载到新 54 维模型。已有同名运行会被程序拒绝覆盖；跨机器不能保证每一步轨迹相同。检查点保存模型权重，不含完整优化器和回放状态。

正式输出位于 `runs/approach_settle_300k_s1/`：

| 输出 | 用于复现或核对 |
| --- | --- |
| `settings.json`、`agent_config.json`、`manifest.json` | 实际配置、模型输入、依赖及上游源码版本 |
| `status.json`、`progress.csv`、`train_episodes.csv` | 是否完成、交互和更新次数、训练统计 |
| `validation.csv`、`validation/step_00250000/episodes.csv` | 周期验证成绩及所选阶段的逐场景结果 |
| `best_validation.json`、`checkpoints/best.pt` | 选模依据、对应步数与可回放权重；同目录 JSON 含 SHA-256 |

### 5.1 生成图和展示视频

```bash
python scripts/plot_results.py --run approach_settle_300k_s1
python -u scripts/export_best_demo.py --run approach_settle_300k_s1
```

训练图从保存的 CSV 生成，位于运行目录的 `figures/`。视频脚本根据 `best_validation.json` 找到对应验证阶段，再从该阶段的 `episodes.csv` 选择末尾严格停稳且最终水平误差最小的 MPC 场景。回放使用该权重保存的 MPC 配置（本实验为 512 候选），默认翻转 EGL 画面；若机器的默认画面已正向，使用 `--no-flip`。终端 `Video:` 打印实际文件路径。若初始状态不一致、严格停稳未复现或视频解码检查失败，不应把该录像当作成功案例。录制时如遇旧版 imageio-ffmpeg 的 `pkg_resources` 缺失，可在项目环境安装 `setuptools==80.9.0` 后再试。

展示配文建议：**「TD-MPC2 推杯仿真 · 25 万步检查点 · 从固定验证场景选取的直立停稳案例」**。成功案例展示与独立测试分开报告；本页不把尚未导出的 MP4 写成已有产物。

### 5.2 在新场景对比新旧模型

保留旧基线的运行目录（含配置、manifest 和 `final.pt`）。把下面第一条的路径改成旧运行的实际位置。两条命令都评测 5001–5020、1024 候选，并分别输出有无撤离两组结果：

```bash
python -u scripts/compare_mpc_retreat.py \
  --run "$HOME/projects/coffee_push_original_baseline_300k/tdmpc2-reacher-lab/runs/original_300k_s1" \
  --samples 1024 --seeds $(seq 5001 5020)

python -u scripts/compare_mpc_retreat.py \
  --run approach_settle_300k_s1 --best --samples 1024 --seeds $(seq 5001 5020)
```

对比两个 `Results:` 目录的 `summary.json` 和逐场景记录。先比新旧的 `mpc`，再比各自 `mpc` 与 `retreat`。检查同种子的初始杯子与目标位置，或从轨迹和对应记录核对配对；新旧观测长度不同，初始观测哈希不能跨模型直接比较。重点报告最终成功、最终水平误差、首次进水平目标区的杯速以及 `strict_hold_hand_clear`；没进区时杯速为 null，应另计未进区数。**这些命令是复核方案，不是已完成的新版独立成绩。**

## 6. 发布记录

**2026-11-19 补充演示：** 首次纯模型回放的场景 210 虽末尾稳定，但中途杯体明显倾斜，说明“末尾稳定”不能代替“全程平稳”。现已提供[混合控制视频、轨迹和复现说明](demos/hybrid_scene210/README.md)：前 40 步使用受约束的 TD-MPC2 动作，接触推杯及撤离主要使用规则参考。该单场景演示最大倾角 2.13°、最终水平误差 1.74 cm、最后连续 233 步稳定。这是控制规则加入后的效果，不替换或提高本报告记录的纯模型成功率。

[下载本次训练权重与日志（GitHub Release）](https://github.com/Huangyi127/TD-MPC2-/releases/tag/coffee-push-approach-settle-300k)。发布页提供 25 万步的 `best.pt`、30 万步的 `final.pt`、全量检查点包、训练日志及 SHA-256 校验文件。只做评测可单独下载需要的权重；全量包保留 `checkpoints/` 目录结构和各权重对应的 JSON。权重不包含优化器或经验回放。

本页的训练数字来自该轮保存的 `status.json`、`settings.json`、`validation.csv` 和 `best_validation.json`。并入 GitHub 时，应把本页与表中链接的最终版代码和配置放在同一提交中。若一起发布结果，使用小体积 CSV/JSON、曲线或实际录出的精选片段；精选片段应注明检查点和场景。仓库当前默认忽略 `runs/`、权重、MP4、上游 checkout 和本地环境。当前证据是单训练种子的仿真结果；不能外推为真机效果、跨种子普遍提升，或把这一轮组合改动当作单因素消融。
