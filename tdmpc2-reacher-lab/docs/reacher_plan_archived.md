# TD-MPC2 Reacher Lab：世界模型驱动的二维机械臂控制与规划效率分析

> 项目规划 v1.0 · 2026-10-18 · 面向零基础研一学生 · 预计 7 天，每天投入 4–6 小时。
> 当前状态：只完成项目规划，尚未安装环境、实现脚本或产生训练结果。下文目录、指标和展示图均为待完成目标，不是已有成果。

## 1. 项目选择：一周到底做什么

**在 MuJoCo 仿真中，让一个二维双关节机械臂自动把末端移到随机目标位置。基于官方 TD-MPC2 完成训练，再比较“使用规划、减少规划计算量、直接使用策略”三种控制方式的效果和速度。**

建议 GitHub 仓库名：`tdmpc2-reacher-lab`。

这是一个“具身控制 / 世界模型 / 模型强化学习”入门项目。它展示训练、仿真、评估、实验设计和工程复现能力，适合作为求职作品集中的第一个项目；单个简单仿真任务本身不足以证明具备真机部署或 VLA 训练经验。

你提到的 π0.5 单手铲胶带可以作为长期目标，但不适合作为这次的首周任务：它通常还需要机械臂、工具、演示数据、接触建模和部署调试。π0.5 属于视觉语言动作模型路线；TD-MPC2 是学习世界模型并在隐空间中规划的控制路线，不能简单替换模型就得到同一个真机任务。[1][2]

这次使用 **DMControl 的 `reacher-easy`**，先选状态输入：关节相关状态、速度、末端到目标的相对位置。录像用相机画面展示，但控制器不看图片。README 和简历必须明确这一点。

为什么选择它：

- 能直接看到机械臂“从乱动到到达目标”，演示清楚。
- 官方代码已经接入 DMControl，避免第一周重写仿真环境。
- 官方 Reacher 目标位置会随机变化，可评估多种初始条件；奖励是稀疏到达奖励，不自行包装成已有复杂操作能力。[3]
- 实验重心放在规划成本与收益的测量，不要求提出新算法。

**首周边界：一个任务、状态输入、单卡训练、三种控制方式。** 图片输入、真实机器人、铲胶带、ROS 2、自定义接触任务、训练大模型，放到后续迭代。

## 2. 最终要交付的成果

| 成果 | 具体内容 | 验收方式 |
| --- | --- | --- |
| 演示视频 | 随机动作、训练后 TD-MPC2、关闭规划的策略，使用同一初始场景并排展示 | 一段约 20–40 秒 MP4；README 放短 GIF，完整视频附链接 |
| 学习曲线 | 横轴环境交互步数，纵轴评估平均回报；有多个训练种子时展示均值和波动 | PNG + 对应 CSV，图中写明种子数 |
| 规划成本对比 | 默认规划、较少规划迭代、策略直接输出三种方式 | 平均回报、到达率、动作计算耗时表；一张回报与耗时散点图 |
| 可解释轨迹图 | 末端轨迹、起点、目标区域；展示一个成功案例和一个失败案例 | PNG，明确所用评估种子 |
| 可复现实验 | 环境锁定、上游提交号、训练和评估命令、原始结果、配置 | 别人按 README 能从环境检查走到评估 |
| 项目报告 | 约 1–2 页：任务、方法、实验、发现、限制 | `docs/report.md` |

不提前承诺成功率。建议把“最终策略平均回报高于随机动作，且多数评估回合能到达目标”作为性能目标。如果未达到，保留真实结果与失败分析，明确写为部分复现。

最低完整版本：**1 个训练种子 + 20 个固定评估场景 + 三种控制方式 + 1 个随机动作对照 + 视频 + 两张实验图 + 复现说明。**

标准版本：3 个训练种子，每个种子使用相同的 20 个独立评估场景。训练步数根据实测吞吐决定，不为凑结果无限增加实验。

## 3. 完整技术栈与设备分工

| 层次 | 选择 | 你需要掌握什么 |
| --- | --- | --- |
| 开发与系统 | Windows 编辑文档；Ubuntu 执行训练；VS Code Remote SSH 可选 | 区分本机终端与远程终端，知道文件在哪台机器 |
| 环境管理 | Conda，优先沿用上游 `docker/environment.yaml` | 创建、激活、导出环境 |
| 编程与模型 | Python、PyTorch、TD-MPC2 官方实现 | 看懂训练入口、状态输入、动作输出、保存权重 |
| 仿真 | MuJoCo + DMControl Reacher | reset、step、reward、render |
| 实验配置 | Hydra / YAML | 用命令行覆写任务、种子、步数与规划参数 |
| 数据与绘图 | NumPy、Pandas、Matplotlib | 逐回合保存 CSV，再从 CSV 出图 |
| 录像 | ImageIO / imageio-ffmpeg；FFmpeg 可选用于拼接 | 输出 MP4、生成 GIF、加标题 |
| 远程运行 | SSH、tmux、scp、`nvidia-smi` | 连接、保持训练运行、取回成果 |
| 版本与展示 | Git、GitHub、Markdown、GitHub Releases | 记录代码与小型结果，单独发布权重 |
| 实验追踪 | 首周使用本地 CSV；W&B 可选 | 不依赖在线账号完成项目 |

依赖基线以**实际克隆的上游提交**为准。查阅时官方环境包含 Python 3.11、PyTorch 2.7.1、DMControl 1.0.16、MuJoCo 3.1.2；不要自行把所有包升级到最新版。[4]

### 设备怎么选

- **Ubuntu + RTX 4060：首选。** 先运行 `nvidia-smi` 确认实际显存，再检查内存；官方单任务建议至少 8 GB 显存、12 GB 系统内存。建议本项目机器有 16 GB 以上内存，预留约 20–30 GB 磁盘作为工程预算，实际占用以安装和日志为准。[1]
- **本机 WSL + Ubuntu：** 编辑、Git、SSH、绘图均可。只有 `nvidia-smi` 与 PyTorch CUDA 检查都通过，才考虑在 WSL 训练；本机 GPU 型号目前未知。
- **实验室 A6000：备用。** 当 4060 显存不足或实测训练太慢时使用。先询问管理员账号、连接方式、调度规则及可用 GPU，遵守实验室分配方式；不能因为能登录就直接占卡。
- 同一实验固定在同一型号 GPU 上测速度。不同 GPU 上的结果不能直接当作算法加速比。

A6000 不会自动解决驱动、依赖和仿真速度问题。先在一台机器跑通闭环，再迁移代码，首周不做多机分布式训练。

## 4. 先理解这几个概念

- **观测 observation：** 控制器当前知道的信息，例如关节速度和目标相对位置。
- **动作 action：** 施加给关节的连续控制量，不是“向左走”这样的文本指令。
- **奖励 reward：** 环境对当前行为的评分；回报 return 是整回合奖励的累计。
- **世界模型 world model：** 在压缩的状态表示中，预测动作造成的变化和奖励，并配合价值估计。
- **MPC：** 每一步在学到的模型中比较多个候选动作序列，只执行选中序列的第一个动作，然后重新观察和规划。
- **策略 policy：** 直接从当前表示输出动作；TD-MPC2 同时学习策略，可作为关闭在线规划的对照。
- **seed：** 随机数种子。训练种子决定一次学习过程的随机性，评估种子决定测试场景；两者要分开记录。

本项目的数据流：

```text
仿真环境输出状态 → 编码器 → 隐状态
                            ↓
                  世界模型预测 + 价值评估
                            ↓
                  规划选择动作 / 策略直接输出
                            ↓
                   机械臂执行 → 新状态与奖励

交互数据 → 经验回放 → 更新世界模型、价值网络和策略
```

每天只补当天需要的概念，不要求先读完整个强化学习教材。

## 5. 一周排期：每天结束时必须留下什么

| 日期 | 工作内容 | 当天可检查的交付物 | 超时后的处理 |
| --- | --- | --- | --- |
| Day 1 | 了解任务；检查 GPU；创建环境；随机动作运行与渲染；跑训练冒烟测试 | 环境检查记录、随机动作 MP4、安装问题记录 | 安装问题超过 3 小时就缩小到 CUDA / 渲染单项排错，不启动更多环境 |
| Day 2 | 完成一次短训练；估算吞吐；确认 CSV 和权重；实现独立评估入口 | 10k 步短跑结果、可加载权重、评估 CSV | 尚未闭环时停止做扩展与美化 |
| Day 3 | 训练第一个正式模型；整理学习曲线 | 约 100k 步起的训练、最终权重、回报曲线、首个训练后视频 | 无学习趋势时先查奖励和实际更新，不盲目扩大模型 |
| Day 4 | 用同一权重完成三种控制方式和随机动作对照；补齐指标 | 固定场景评估 CSV、速度与回报图、轨迹图 | 不加入新的 RL 算法作为基线 |
| Day 5 | 时间充足时补训练种子 2、3；完成失败案例分析 | 多种子统计，或明确标注单种子结果 | 保留最低版本，取消噪声扩展 |
| Day 6 | 录制对比视频；写报告、安装说明、上游修改说明 | GIF、MP4、报告初稿、完整命令 | 不花一天做复杂网页 |
| Day 7 | 按文档检查复现；整理 GitHub；准备 3 分钟讲解 | 仓库可展示、结果可追溯、简历描述使用真实数据 | 明确未完成项，不把计划写成结果 |

预算建议：100k 步/训练种子起步，必要时增加到 200k–300k；这只是工程预算，不保证收敛。不要使用官方默认千万步配置直接开跑。

Day 2 计时要覆盖随机探索结束后的实际更新阶段，单看刚启动时的速度没有代表性。用稳定阶段的实测 `steps/s` 估算剩余耗时，额外留出评估和首次编译成本。若总训练预算超过剩余时间的约一半，只做一个训练种子。

## 6. 新手操作路线：从连接到第一次训练

以下是后续执行指南，**本规划创建时未在你的设备上执行或验证**。Linux 代码块在 Ubuntu / WSL 的 Bash 中运行；不要直接粘到 Windows PowerShell。

### 6.1 连接 Ubuntu 4060 或实验室服务器

先取得 `用户名、主机地址、SSH 端口、是否需要 VPN/跳板机、GPU 使用规则`。在 Windows PowerShell 中连接：

```powershell
# 把大写占位内容换成管理员提供的真实值，不保留占位符。
ssh -p PORT USER@HOST
```

首次连接时核对管理员给出的主机指纹。密码输入时屏幕不显示字符属于正常现象。

登录后，以下命令在远程 Ubuntu 中执行：

```bash
hostname
pwd
nvidia-smi
free -h
df -h "$HOME"
conda --version
git --version
```

把非敏感的 GPU 型号、显存、内存、系统版本记到 `docs/setup.md`。主机地址、账号、密码和密钥不要写到公开仓库。若没有 Conda，按 Miniforge 官方安装说明安装到自己的用户目录；实验室机器先使用管理员已有的环境管理方式。[9]

在没有调度器、且已分配给你使用的机器上，可用 tmux 保持训练：

```bash
tmux new -s tdmpc2
# 在这个会话中运行后面的安装或训练命令。
# 暂时离开：先按 Ctrl+B，松开，再按 D。
# 再次连接后恢复：
tmux attach -t tdmpc2
```

如果实验室采用 Slurm 等调度器，申请计算资源后按管理员规定运行，不在登录节点训练，也不把 tmux 当作申请 GPU 的替代品。

### 6.2 获取上游与固定版本

下面从 Ubuntu 的用户目录开始。这个 Linux 副本与当前 Windows 上的规划目录是不同位置，后续需要用 Git 或 scp 同步。

```bash
mkdir -p ~/projects/tdmpc2-reacher-lab/external
cd ~/projects/tdmpc2-reacher-lab
mkdir -p docs results
git clone https://github.com/nicklashansen/tdmpc2.git external/tdmpc2
git -C external/tdmpc2 rev-parse HEAD > docs/upstream_commit.txt
conda env create -f external/tdmpc2/docker/environment.yaml
conda activate tdmpc2
python -m pip install matplotlib==3.8.4
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

通过条件：CUDA 为 `True`，设备名符合当前机器。失败就先排查驱动和 PyTorch 环境，不继续训练。通常无需为运行 PyTorch 另装整套 CUDA Toolkit，首先验证已有驱动与上游环境能否配合工作。

Conda 环境名若已经存在，应先检查是否属于其他项目，不覆盖或删除别人的环境。驱动或依赖冲突时记录具体报错，参考上游 Dockerfile 排查系统库；不要随机尝试几十组版本。[4][5]

### 6.3 先做渲染与随机动作检查

```bash
export MUJOCO_GL=egl
python - <<'PY'
from dm_control import suite
import imageio.v2 as imageio
import numpy as np

env = suite.load('reacher', 'easy', task_kwargs={'random': 42})
env.reset()
spec = env.action_spec()
rng = np.random.default_rng(42)
with imageio.get_writer('results/random_smoke.mp4', fps=25) as video:
    for _ in range(200):
        env.step(rng.uniform(spec.minimum, spec.maximum).astype(spec.dtype))
        video.append_data(env.physics.render(height=384, width=384, camera_id=0))
print('saved: results/random_smoke.mp4')
PY
```

这只是渲染冒烟测试，不计入正式对照实验；正式实验统一使用 TD-MPC2 的环境包装器。若 EGL 报错，检查 NVIDIA 驱动与 EGL 库；可尝试 `MUJOCO_GL=osmesa`，但需要相应系统库。不要把训练和无头渲染问题混在一起排查。

### 6.4 官方训练入口：先 10k 步，再正式训练

```bash
cd ~/projects/tdmpc2-reacher-lab/external/tdmpc2/tdmpc2
python train.py task=reacher-easy obs=state model_size=5 steps=10000 seed=1 exp_name=smoke enable_wandb=false save_csv=true save_agent=true save_video=false compile=false eval_freq=5000 eval_episodes=3
```

确认这个目录下生成 `logs/reacher-easy/1/smoke/eval.csv` 和 `logs/reacher-easy/1/smoke/models/final.pt`，并检查曲线数据及权重文件非空。路径来自当前上游解析逻辑；如果换了提交，以终端打印的 Work dir 为准。[6]

短跑成功后再执行：

```bash
python train.py task=reacher-easy obs=state model_size=5 steps=100000 seed=1 exp_name=baseline_100k enable_wandb=false save_csv=true save_agent=true save_video=false compile=false eval_freq=10000 eval_episodes=5
```

先关闭编译方便排错；若速度不够，再用短跑比较 `compile=true`，保持正式实验配置一致。想加训练种子时分别运行 `seed=2`、`seed=3`，不要同时挤占一张显卡。

### 6.5 导出一个检查视频

保持在上面的 `external/tdmpc2/tdmpc2` 目录：

```bash
python evaluate.py task=reacher-easy obs=state model_size=5 checkpoint=logs/reacher-easy/1/baseline_100k/models/final.pt seed=101 exp_name=video_check eval_episodes=1 save_video=true compile=false
```

在对应 Work dir 的 `videos/` 下寻找 MP4。这个命令用于确认模型能加载和录像；**正式数值对比使用第 7 节规划的自定义评估脚本**。

从本机 Windows PowerShell 取回检查视频的示例：

```powershell
# scp 的端口参数是大写 -P；SSH 的端口参数是小写 -p。
scp -P PORT USER@HOST:~/projects/tdmpc2-reacher-lab/external/tdmpc2/tdmpc2/logs/reacher-easy/101/video_check/videos/reacher-easy-0.mp4 .
```

### 6.6 当前官方代码需要注意的细节

- 关闭 W&B 后，logger 会关闭训练中的录像；因此本项目训练时不录像，单独评估时录像。查阅版本中 logger 提前缓存了 `save_agent` 标志，正常训练结束仍可保存最终模型，但必须通过短跑实测确认。[7]
- 官方独立 `evaluate.py` 查阅版本调用动作时没有显式设置 `eval_mode=True`；正式评估脚本要显式传入，并与训练中的评估方式一致。即使如此，规划仍可能包含随机采样，应固定随机种子，不能宣称完全确定性。[8]
- 官方默认本地 CSV 主要记录评估回报；逐回合耗时、到达率和末端轨迹需要自己采集。
- 最终权重保存不代表支持完整恢复训练。若增加中途保存，这些权重首先用于评估；恢复训练还涉及优化器、经验回放、计数器及随机数状态，首周不实现完整断点续训。

## 7. 实验设计：这是项目最能体现自己工作的部分

### 7.1 对照组与控制变量

同一个训练后的权重，评估以下配置；不分别训练三套模型：

| 组别 | 评估设置 | 回答的问题 |
| --- | --- | --- |
| Random | 在合法动作范围内均匀随机采样 | 学习后是否优于无学习行为？ |
| Policy only | `mpc=false`，动作调用 `eval_mode=True` | 去掉在线规划后，效果与速度如何变化？ |
| MPC light | `mpc=true`，`iterations=1` | 减少规划迭代能省多少时间？ |
| MPC default | `mpc=true`，`iterations=6` | 默认规划预算的控制表现如何？ |

其余规划设置和模型结构保持一致，采用所固定上游配置。`mpc=false` 是该模型内部策略的消融，不等同于另外训练的 SAC，也不能据此宣称 TD-MPC2 优于其他 RL 算法。

训练种子：优先 1，时间允许再补 2、3。评估场景种子：101–120，与训练种子分离。所有组每个回合重新构造同一环境种子，以保证目标和初始状态对应；仅初始化一次环境再连续 reset 不足以保证各组场景逐一对应。

### 7.2 正式评估脚本的接口与实现要求

计划新增 `scripts/evaluate_suite.py`，以下是**待实现的接口规范，目前不能直接运行**：

```bash
python scripts/evaluate_suite.py --checkpoint /absolute/path/final.pt --train-seed 1 --eval-seeds 101:120 --modes random policy light default --output results/raw/train_seed_1.csv
python scripts/plot_results.py --input results/raw --output results/figures
```

实现要求：

1. 复用上游配置解析和环境工厂，使用与训练相同的动作重复、回合长度、观测拼接及动作范围；不要拿裸 DMControl 的结果混入正式表格。
2. 每个场景重新设定环境种子，另外设定控制器 / 随机动作的 RNG；不同组开始前重新初始化 agent 或清理规划缓存，每回合第一步正确传入 `t0=True`。
3. 三个学习控制组均显式调用 `agent.act(..., eval_mode=True)`，模型处于评估模式；评估期间不更新参数。
4. 提供可靠访问底层 MuJoCo physics 的适配函数，提取 finger / target 二维位置和几何半径；先验证穿透包装器的访问路径，不在脚本里猜测层数。
5. CSV 每行一个评估回合；保存逐回合汇总及必要的轨迹明细，绘图只读取已保存数据。
6. 录像单独跑固定场景，不把渲染、编码和写文件耗时算进动作计算延迟。

建议逐回合字段：`train_seed, eval_seed, mode, checkpoint, env_steps, episode_return, reached, reach_fraction, first_reach_step, final_distance_m, action_latency_mean_ms, action_latency_p95_ms, gpu_name, compile`。动作计算耗时的 P95 应从实际动作耗时样本计算，不从各回合平均耗时推算。

### 7.3 指标定义与统计口径

- **回报：** 官方包装器返回的逐步奖励累计。保留原始尺度，不直接套用其他论文的归一化分数。
- **到达判定：** 末端中心到目标中心距离不超过目标半径与末端半径之和，与固定版本的环境奖励条件核对；一回合内曾满足就记 `reached=1`。这是项目自定义的“曾到达率”，不是环境内置成功率。[3]
- **到达占比：** 回合内满足上述条件的控制步数占比，用于区分短暂碰到与持续停留。包装器可能重复两个物理控制步，指标统一在每个外层控制步结束时采样，不要求与累计奖励逐点相等。
- **首次到达步数：** 第一次到达的外层控制步；未到达记为空值，并同时报告失败数，不把失败当成 0 步。
- **动作计算耗时：** `perf_counter` 计时，计时前后 `torch.cuda.synchronize()`；计入从输入状态到返回 CPU 动作的端到端调用，排除环境推进和渲染。预热在单独场景完成，之后重置 RNG 与规划状态再开始正式计时；均值与 P95 同时报告。
- **末端轨迹：** 单位米；画实际执行后的二维位置，不把隐空间预测直接画成物理坐标。

先对每个训练种子汇总其 20 个场景，再对训练种子汇总均值与标准差。若只有 1 个训练种子，场景间的波动只能称为场景波动，不能充当训练稳定性证据。

不预设“默认规划一定最好”。如果简单任务上 policy only 已经接近默认规划，结论可以是“在该任务与评估范围内，额外规划收益有限”，这同样是有效发现。

### 7.4 只在主线全部完成后考虑的加分项

选择一个即可：

- 对状态观测加入小幅噪声，测试三种方式的退化。噪声按训练观测各维标准差缩放，固定噪声种子；写清这是测试时扰动，不能称为已解决真机迁移。
- 在训练的早期、中期、最终保存评估权重，补充学习过程视频。上游未必默认保存这些时间点，需要明确加保存逻辑。

首周不同时加入新任务、新算法、视觉输入与噪声实验。

## 8. GitHub 仓库最终结构

下面是**目标结构**，目前只有本规划文件已经创建：

```text
tdmpc2-reacher-lab/
├── README.md                    # 最终替换为成果首页；本规划移动到 docs/project_plan.md
├── LICENSE                      # 自己代码的许可证；第三方许可证分别保留
├── THIRD_PARTY_NOTICES.md        # 上游链接、提交号、许可证与使用范围
├── .gitignore
├── environment.yml              # 整理后的复现环境
├── requirements-lock.txt        # 实际跑通后的 pip freeze 快照
├── external/tdmpc2/             # 建议最终登记为固定提交的 Git submodule
├── patches/                     # 如修改上游，保留补丁与应用说明
├── scripts/
│   ├── check_env.py
│   ├── train.sh
│   ├── evaluate_suite.py
│   ├── plot_results.py
│   └── make_demo.py
├── configs/                     # 项目实验配置与已运行命令
├── docs/
│   ├── project_plan.md
│   ├── setup.md
│   ├── report.md
│   └── upstream_commit.txt
├── results/
│   ├── raw/                     # 逐回合 CSV、学习曲线原始数据
│   ├── figures/                 # learning_curve.png、latency_return.png、trajectory.png
│   └── summary.csv
└── assets/
    ├── demo.gif
    └── demo_poster.png
```

成果首页顺序：一句话说明任务 → GIF → 自己做了什么 → 真实结果表 → 安装与运行 → 实验设置 → 限制与失败案例 → 上游致谢。

GitHub 发布要求：

- 上游代码推荐 submodule，记录提交；克隆说明使用 `git clone --recurse-submodules`。第 6 节的普通克隆只是首次跑通方式，最终整理时登记 submodule，不能让外层 Git 仓库悄悄漏掉嵌套代码。
- 自己的贡献写为：环境复现、统一评估脚本、规划消融、延迟测量、轨迹可视化和结果分析。TD-MPC2 算法与网络实现归属上游。
- 上游采用 MIT 许可证；分发上游代码或修改副本时保留对应版权与许可证。[10]
- 不提交 Conda 环境目录、经验回放、缓存、远程账号、密钥或完整训练日志目录；`.gitignore` 忽略 `logs/`、`wandb/`、`checkpoints/`、`__pycache__/` 等，但保留小型结果 CSV。
- 权重通过 Release 发布，并附 SHA256、对应配置、上游提交和训练种子；未公开权重时至少提供完整训练命令。报告应说明权重是否可下载。
- README 用小 GIF 直接展示，MP4 放 Release 或仓库支持的视频附件，并测试链接。不要只写“运行后可看到效果”。
- Linux 环境跑通后导出 `conda env export --no-builds` 与 `python -m pip freeze`，公开前删除环境导出里的本机绝对 `prefix` 等个人路径。

## 9. 常见卡点与缩减方案

| 问题 | 首先检查 | 可接受的缩减 |
| --- | --- | --- |
| CUDA 不可用 | 当前是否激活正确环境、驱动、torch 版本、分配到的 GPU | 换到已配置好的 Ubuntu 机器，不同时重装三台 |
| EGL / 无头渲染失败 | 先单独跑第 6.3 节，检查系统 EGL / OSMesa 依赖 | 暂时只训练，另行解决录像；最终交付前仍需补可视化 |
| 显存或内存不足 | `nvidia-smi`、系统内存、其他进程、buffer 设置 | 自己的试验可从 batch size 256 减至 128，记录偏离；仍不够再用 A6000 |
| 学不到到达行为 | 是否真的进入参数更新、回报是否有效、任务是否选对 | 单种子增加步数；保留失败记录，不暗改奖励冒充原任务 |
| 训练耗时过长 | 稳定阶段步速、评估频率、编译收益 | 保留一个训练种子，减少训练期评估回合；最终固定场景评估仍保留 |
| SSH 中断 | tmux 是否仍在运行；计算任务是否被管理员终止 | 恢复已有会话，不误启动重复任务 |
| 时间只剩两天 | 主线是否已跑通、有无可加载权重 | 删除加分项与多种子目标，优先完善视频、原始数据和说明 |

如果第 3 天仍未得到可加载的训练权重，就把完成目标降为“官方权重评估 + 规划消融 + 复现失败分析”；先在官方模型页确认是否有匹配任务与结构的单任务权重，不能假定一定有。该版本必须注明使用预训练模型，不能写成完成了自主训练。[11]

## 10. 求职展示与讲解准备

结果出来前，不把下面这段当作已完成的简历经历。完成后将方括号替换为实测结果，未完成的部分直接删除：

> 基于 TD-MPC2 与 MuJoCo/DMControl 完成二维机械臂目标到达项目，构建固定场景评估与视频展示流程；在 [N] 个训练种子、每种子 20 个场景上比较在线规划与策略直接控制，分析平均回报、到达率和动作计算耗时，观察到 [真实发现]；提供代码、配置、原始实验结果与可复现说明。

3 分钟讲解顺序：

1. 20 秒：展示机械臂任务和对比视频。
2. 40 秒：解释 TD-MPC2 如何学习世界模型并选择动作。
3. 60 秒：展示自己实现的评估流程和成本收益实验。
4. 40 秒：说明一个失败案例、一个限制以及下一步怎么改。
5. 20 秒：指出仓库复现入口和自己的具体代码贡献。

应能回答：为什么状态输入也算具身控制？世界模型预测的是什么？为什么只执行规划序列的第一个动作？关闭规划究竟改变了什么？为什么不直接对比不同 GPU 的延迟？曾到达率和持续停留有什么区别？为什么不能把录像称为视觉策略？

后续第二阶段可以沿用这套评估工程，扩展到单臂推物或其他现成操作任务；有可靠真机平台与数据后，再单独规划 VLA 微调与部署项目。

## 11. 完成检查清单

- [ ] 已记录可用设备、驱动、GPU、内存与上游提交。
- [ ] CUDA 检查和随机动作渲染通过。
- [ ] 短训练产生 CSV 与可加载权重。
- [ ] 至少一个正式训练种子完成，或明确注明预训练评估替代版本。
- [ ] 四个对照组使用一致的环境与固定评估场景。
- [ ] 到达率来自明确几何判定，没有误用环境默认 success 字段。
- [ ] 动作耗时完成 CUDA 同步、预热，且不包含渲染。
- [ ] 结果表、曲线、轨迹图均能追溯到原始数据。
- [ ] 对比视频包含方法名与场景种子，未只挑成功场景当作统计证据。
- [ ] GitHub 包含复现命令、上游声明、环境信息、结果和限制。
- [ ] 所有简历数字来自实际测量，能讲清楚自己的贡献。

## 12. 官方资料与核验来源

查阅日期：2026-10-18。链接到 main 的代码可能继续变化，开始执行时必须保存实际提交号。上述命令为依据查阅版本编写的操作指南，不代表已经在你的硬件上测试通过。

1. [TD-MPC2 官方仓库：任务、硬件要求与使用入口](https://github.com/nicklashansen/tdmpc2)。
2. [π0.5 官方论文](https://www.pi.website/download/pi05.pdf)。
3. [DeepMind Reacher 环境：观测、随机初始化与奖励](https://github.com/google-deepmind/dm_control/blob/main/dm_control/suite/reacher.py)。
4. [TD-MPC2 官方环境文件](https://github.com/nicklashansen/tdmpc2/blob/main/docker/environment.yaml)。
5. [TD-MPC2 Dockerfile：系统依赖参考](https://github.com/nicklashansen/tdmpc2/blob/main/docker/Dockerfile)。
6. [配置解析与输出路径](https://github.com/nicklashansen/tdmpc2/blob/main/tdmpc2/common/parser.py)、[训练入口](https://github.com/nicklashansen/tdmpc2/blob/main/tdmpc2/train.py)。
7. [日志、录像与模型保存](https://github.com/nicklashansen/tdmpc2/blob/main/tdmpc2/common/logger.py)。
8. [独立评估入口](https://github.com/nicklashansen/tdmpc2/blob/main/tdmpc2/evaluate.py)、[训练期评估](https://github.com/nicklashansen/tdmpc2/blob/main/tdmpc2/trainer/online_trainer.py)、[动作选择与规划实现](https://github.com/nicklashansen/tdmpc2/blob/main/tdmpc2/tdmpc2.py)、[默认配置](https://github.com/nicklashansen/tdmpc2/blob/main/tdmpc2/config.yaml)。
9. [Miniforge 官方安装说明](https://github.com/conda-forge/miniforge)。
10. [TD-MPC2 MIT 许可证](https://github.com/nicklashansen/tdmpc2/blob/main/LICENSE)。
11. [TD-MPC2 官方模型页](https://www.tdmpc2.com/models)。
