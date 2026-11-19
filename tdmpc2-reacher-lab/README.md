# 基于 TD-MPC2 的机械臂推杯入位：将杯子推到咖啡机下方

**最新结果：** [最终实验报告](FINAL_REPORT.md)记录已完成的训练与改进过程；[混合控制演示](demos/hybrid_scene210/README.md)提供视频、逐步轨迹和复现方法。[观看视频](demos/hybrid_scene210/recording/hybrid_demo.mp4)。该演示的接触推杯和撤离阶段主要由规则控制，需与纯 TD-MPC2 评测区分。

**2026-11-08 稳定推杯版本：[Ubuntu 20.04 训练说明](docs/Ubuntu20稳定推杯训练.md)。** 针对推过头、到位后继续滑走新增可观测速度、稳定奖励、严格停留评测和最佳验证权重选择；入口为 `scripts/train_stable.py`。保留原始基线，新增变体需从头训练。

**训练代码入口：[训练入门](docs/训练入门.md)。** 先运行 `scripts/train_smoke.py` 验证真实参数更新、权重保存和闭环评测，再运行 `scripts/train_baseline.py`。算法复用固定提交的官方 TD-MPC2，网络、损失与规划器不作修改；新版 Meta-World 接口与训练工程由本项目实现。

下方保留的是早期项目设计。已完成实验的实际运行参数、指标与限制以[最终实验报告](FINAL_REPORT.md)为准；不要将早期规划目标视作已验证结果。

双端开发：[Windows / Ubuntu Git 同步指南](docs/git_sync.md)。

> 详细执行入口：[推杯入位详细执行计划](docs/执行计划.md)。包含 A–I 九个阶段的操作步骤、逐项工时、依赖关系、验收标准、摩擦随机化实验与求职交付。
> 推荐完整周期约 3–4 周，人工 50–73 小时，另留 10–15 小时缓冲；机器训练时间按实测吞吐另计。下面保留的是 v2.0 初步方案，其中七天安排仅作早期冲刺参考；排期、评测规模与实验范围以详细计划为准。
> 早期规划中的接口约定不全部等于现有实现。首版优先提供基础训练与评测，摩擦随机化与严格姿态稳定指标尚未实现。

远程仓库：[GitHub · Huangyi127/TD-MPC2-](https://github.com/Huangyi127/TD-MPC2-)。当前沿用已有本地文件夹。后续执行以[详细计划](docs/执行计划.md)为依据，本文件保留任务背景与初步技术说明。

## 1. 项目目标与范围

**让仿真中的 Sawyer 单臂接近桌面杯子，通过接触把杯子移动到咖啡机下方的指定区域；使用 TD-MPC2 学习控制，并展示训练过程、成功与失败案例、规划带来的效果与计算开销。**

直接使用 Meta-World 的 **Coffee Push** 任务。官方任务说明就是把杯子推到咖啡机下方，因此首周不从零建模杯子、咖啡机或机器人，也不自己写接触物理。[1]

任务过程：杯子从随机初始位置开始 → 机械臂接近并接触杯子 → 杯子朝目标区域移动 → 评估是否入位以及能否停留。

| 内容 | 首周范围 |
| --- | --- |
| 机器人与场景 | Meta-World 自带 Sawyer 机械臂、杯子、桌面和咖啡机场景 |
| 环境 | 主线使用 Coffee Push v3，固定实际使用的 Meta-World 提交 |
| 算法 | TD-MPC2 官方实现，保留核心网络与损失，新增环境适配和评估工程 |
| 输入 | 环境提供的低维状态与可观测目标；实际维度通过运行输出记录 |
| 输出 | 环境的四维动作：末端 XYZ 增量控制与夹爪控制，不是逐关节力矩 |
| 数据 | 在线仿真交互产生经验，无需提前采集真人演示 |
| 可视化 | 仿真视频、杯子轨迹、距离曲线、成功率与动作耗时图 |
| 暂不包含 | 真机、相机识别、语言指令、抓起再放置、按咖啡按钮、倒咖啡、ROS 2 |

视频由相机渲染，控制器读取状态。必须写成“状态输入的仿真操作项目”，不能写成视觉策略或 VLA。它能展示接触操作与世界模型实践，但不能代替真机经验。

**“推”也要通过录像和指标核实。** 原环境奖励不等于严格禁止抬杯。首周先保留原动作与奖励，记录杯子高度和姿态；若策略明显抓起搬运，就如实报告，不能把它剪成推杯成功。强制平面推或固定夹爪属于另一个受限任务变体，需要单独命名、重新训练，首周不默认加入。

## 2. 最重要的技术选择：先解决版本兼容

查阅时 TD-MPC2 的官方 Meta-World 包装器使用旧版 V2 注册表及旧 Gym 接口，原任务参数是 `mw-coffee-push`；当前 Meta-World 使用 V3 与 Gymnasium 接口。**不能只安装新版 Meta-World，再把任务名替换一下就认为官方代码可运行。**[2][3]

### 主线：新版 Coffee Push v3 + 小范围环境适配

选择新版，是为了避开旧 `mujoco-py` 和 Gym 依赖链。代价是需要完成一个适配层，这也是本项目的主要工程工作之一。核心 TD-MPC2 算法不重写。

- 项目任务标识约定为 `coffee-push-v3`，明确区别于官方旧标识。
- 使用 Meta-World 的 MT1 单任务、目标可观测接口创建 `coffee-push-v3`；不引入 50 任务训练。
- 查阅时 Meta-World main 标注版本为 3.1.1，要求 Python ≥3.11、Gymnasium ≥1.1、MuJoCo 3.3.0。它与 TD-MPC2 原环境文件的固定依赖并不一致。[3]
- 创建独立环境，整理本项目自己的依赖文件；不在原环境里直接混装，也不把未验证的版本组合宣称为已跑通。
- Day 1 验证现代环境渲染，Day 2 完成 TD-MPC2 冒烟训练；没通过前不启动大规模训练。

### 备选：旧版 V2 的官方复现路线

只有拿到实验室已验证的旧版环境，或确实把官方固定旧提交跑通时才用这条路线。TD-MPC2 官方环境文件注明旧版 Meta-World 的固定提交，并提醒旧 Gym 依赖问题。[4]

官方模型库确实有 `metaworld/mw-coffee-push-2.pt`，可作为旧版路线的预训练演示候选；必须核对模型结构、观测、动作、环境与权重加载兼容性。它不能直接充当 V3 的可用权重，也不能冒充自己训练出的模型。[5]

**首周只完成一条路线。** 默认走 V3；若改用 V2，在配置、报告和所有结果中明确版本，不混合统计。如果两条路线都没跑通，交付时明确为环境适配未完成，不能声称完成 TD-MPC2 控制。

## 3. 完整技术栈与设备安排

| 层次 | 技术 | 用途 |
| --- | --- | --- |
| 操作系统 | Ubuntu；Windows/WSL 作开发与连接端 | Linux 上安装仿真和训练依赖 |
| 环境管理 | Conda + pip，Python 3.11 起步 | 隔离新旧依赖，导出实际可用版本 |
| 算法 | PyTorch + TD-MPC2 官方源码 | 编码器、隐空间动力学、奖励与价值学习、在线规划 |
| 机器人仿真 | Meta-World Coffee Push v3 + 原生 MuJoCo | 提供机器人、杯子、咖啡机、接触和奖励 |
| 环境接口 | Gymnasium + 自定义 TD-MPC2 适配层 | 统一观测、动作、回合终止、渲染 |
| 配置 | Hydra / YAML | 保存步数、种子、规划参数、环境协议 |
| 实验数据 | NumPy / Pandas / CSV | 逐回合指标与逐步轨迹 |
| 绘图 | Matplotlib | 学习曲线、杯子轨迹、距离和耗时图 |
| 视频 | ImageIO / imageio-ffmpeg，FFmpeg 可选 | 导出 MP4、GIF、并排对比 |
| 远程运行 | SSH、tmux、scp | 连接、后台训练、下载结果 |
| 成果发布 | Git / GitHub / Releases / Markdown | 源码、原始结果、报告与权重 |

**本地 WSL 开发，实验室 A6000 优先训练。** 本机显卡尚未核实；官方单任务建议至少 8 GB 显存、12 GB 内存，本项目优先使用内存 ≥16 GB 的机器。磁盘预留约 30 GB 是工程预算，实际以依赖和日志占用为准。[6]

WSL 用于编辑、SSH、Git、查看结果即可；只有确认本机 GPU 和 CUDA 可用后才考虑在 WSL 训练。A6000 用来应对显存不足或正式训练超时，但接触仿真的速度也受 CPU 影响，换更大的 GPU 不一定按比例加速。测算法耗时时固定同一台机器。

不做多机或多卡训练。第一周先确保一张卡上的闭环。

## 4. 怎样使用你的设备：新手操作入口

以下操作指南尚未在你的机器执行。标为 PowerShell 的在 Windows 运行，标为 Bash 的在 Ubuntu/WSL 运行。所有大写占位符都要替换为真实信息。

### 4.1 登录远程 Ubuntu

向管理员取得账号、主机地址、端口、VPN/跳板要求，以及 GPU 是否需要通过调度器申请。Windows PowerShell：

```powershell
ssh -p PORT USER@HOST
```

首次连接核对管理员提供的主机指纹。密码输入不回显是正常现象。登录后在 Ubuntu 检查：

```bash
hostname
nvidia-smi
free -h
df -h "$HOME"
conda --version
git --version
```

记录 GPU、显存、CPU、内存和驱动到 `docs/setup.md`，不公开账号、IP、密码或密钥。没有 Conda 时按管理员建议安装用户级环境管理器。

自己的 4060 台式机或已经获准使用的独占机器上：

```bash
tmux new -s coffee-push
# 在会话中启动后面的工作。
# 离开但不停止程序：Ctrl+B，松开，再按 D。
# 重新连接后恢复：
tmux attach -t coffee-push
```

实验室若使用 Slurm 等调度器，先申请资源，在获分配的计算节点运行；tmux 不代替申请资源。

### 4.2 获取源码与创建独立环境

```bash
mkdir -p ~/projects/tdmpc2-coffee-push/external
cd ~/projects/tdmpc2-coffee-push
mkdir -p docs results checkpoints
git clone https://github.com/nicklashansen/tdmpc2.git external/tdmpc2
git clone https://github.com/Farama-Foundation/Metaworld.git external/metaworld
git -C external/tdmpc2 rev-parse HEAD > docs/tdmpc2_commit.txt
git -C external/metaworld rev-parse HEAD > docs/metaworld_commit.txt
conda create -n coffee-tdmpc2 python=3.11 pip
conda activate coffee-tdmpc2
```

接下来先根据克隆到的 `external/metaworld/pyproject.toml` 和 TD-MPC2 依赖建立 `environment.yml`，核对冲突后安装。**不要直接执行旧规划中的 `conda env create -f .../docker/environment.yaml` 再安装新版 Meta-World。**

依赖整理策略：保留 TD-MPC2 所需 PyTorch、TorchRL/TensorDict 和 Hydra 的配套版本；按所选 Meta-World 版本选择 Gymnasium 与 MuJoCo。先做依赖解析、`pip check`、环境 reset/step、一次模型更新，再锁定版本。DMControl、ManiSkill、旧 Gym、`mujoco-py` 不作为本项目主线的必装包。

预期排错点还包括新版 Gymnasium 下日志接口、wrapper 类型检查及终止接口变化，不只处理 Meta-World 的类名。若环境工厂吞掉导入异常，调试时打印原始错误，避免只看到笼统的 Missing dependencies。

安装成功后的检查命令：

```bash
export MUJOCO_GL=egl
python -m pip check
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
python -c "import metaworld, mujoco, gymnasium; print('environment imports OK')"
```

通过条件是 CUDA 可用、导入成功、依赖无冲突；之后还要实际渲染一段视频。无头渲染失败时单独检查 EGL 与系统图形库，不同时重装模型依赖。

### 4.3 后续脚本的约定入口

下面是**待实现的项目脚本接口**，目前不能直接运行。实现后必须支持从仓库根目录执行，自动找到上游代码：

```bash
# 随机动作测试；应输出环境规格与随机动作视频。
python scripts/check_env.py --task coffee-push-v3 --seed 101 --video results/random_smoke.mp4

# 10k 步仅用于验证训练闭环，不代表能学会推杯。
python scripts/train.py --config configs/coffee_push.yaml --steps 10000 --seed 1 --run smoke

# 正式训练起始预算。
python scripts/train.py --config configs/coffee_push.yaml --steps 300000 --seed 1 --run baseline_300k

# 使用保存的同一份配置与模型，评估三组控制器。
python scripts/evaluate.py --run baseline_300k --checkpoint checkpoints/baseline_300k/final.pt --eval-seeds 101:130 --modes default policy random

# 从原始数据生成图表和演示视频。
python scripts/plot_results.py --input results/raw --output results/figures
python scripts/make_demo.py --run baseline_300k --eval-seeds 101,102,103
```

训练入口负责把命令行参数转成 Hydra 配置并调用上游训练；不得悄悄省略传入参数。实际权重路径、输出路径必须由脚本打印，并写到运行清单。

在 Windows PowerShell 取回远程结果：

```powershell
# scp 端口使用大写 -P，末尾 . 表示下载到当前本机目录。
scp -P PORT -r USER@HOST:~/projects/tdmpc2-coffee-push/results .
```

## 5. 必须实现的模块与接口契约

### 5.1 环境适配层 `src/envs/coffee_push.py`

职责是连接新版环境与 TD-MPC2，不能在适配过程中无意改变任务。

1. **创建：** 使用 MT1 的目标可观测 Coffee Push；保存版本、任务、奖励版本、观测规格和动作范围。目标应实际非零且随任务变化，不仅检查向量长度。
2. **reset：** 将 `(obs, info)` 转成训练器需要的状态返回形式，保留评估用初始场景信息；初始观测必须与实际 reset 后物理状态一致，不沿用旧包装器额外推进但未更新观测的行为。
3. **step：** 将 Gymnasium 五返回值映射到训练器使用的四返回值，并明确填写 `info['success']` 与 `info['terminated']`。只有真实 MDP 终止进入 TD 终止掩码，时间截断只结束回合，不当作真实终止。[7]
4. **协议：** 主线 `action_repeat=1`，最多 500 个环境动作步；以固定版本实际时限为上限。成功不提前结束，记录是否出现过成功、最终是否成功以及连续保持时间。协议写进配置，这不是官方旧 V2 包装器的同等复现。
5. **提前结束：** 底层若发生真实终止/截断立即结束，不继续 step；若实际存在真实终止，启用 TD-MPC2 的 `episodic=true` 并验证掩码，否则保持默认持续任务训练逻辑。
6. **数据类型：** 输出 float32 状态；衔接上游 TensorWrapper，避免重复转 Tensor、错误调用 `.numpy()` 或丢失字段。暴露 `observation_space`、`action_space`、`max_episode_steps`、`render()` 与 `close()`。
7. **接线：** 在上游环境工厂明确路由 `coffee-push-v3`，设置模型所需的观测形状、动作维度、回合长度和随机探索步数；不只新增一个未被调用的 Python 文件。
8. **录像与遥测：** 使用 RGB 渲染；提供杯子位置、目标位置、TCP 位置、高度与姿态采集函数，核对底层 body/site 名称后再用，不猜测 wrapper 层数或直接硬编码未知观测切片。

默认保留原四维动作和奖励，记录实际奖励版本。早期不加入距离奖励、惩罚项、手写引导动作或“成功就重置”，否则无法知道原 TD-MPC2 是否完成任务。

适配验收要覆盖：reset 后观测对应物理状态、动作上下界、500 步时限、终止掩码、种子可复现、录像非空，以及一次真实参数更新。这里的接口检查是必要工作，不需要为每个绘图细节写单元测试。

### 5.2 训练与日志

- 单任务、小模型：`model_size=5`，状态输入，单 GPU；先 10k 步检查，再按实测速率安排 300k，必要时扩至 500k–1M。
- 这些是预算区间，不是成功保证。不能从先前 Reacher 的训练预算推断 Coffee Push 一定收敛。
- 短跑先 `compile=false`，跑通后再测编译收益；正式实验记录实际设置。探索阶段结束后的稳定步速才适合估时。
- 每 10k–25k 步评估一次，初期每次 5 个独立场景。训练期评估使用单独环境和 RNG，不让评估改变训练场景或探索随机数流。
- 本地保存 `step、reward、success_any、success_final、elapsed_seconds` 等指标；不要只依赖官方回报 CSV。
- 至少保存早期、中期和最终评估权重，或按固定间隔保存；训练被打断时也有可展示的中间结果。清楚区分“权重可评估”和“完整恢复训练”。
- 关闭 W&B 时单独检查最终权重保存与录像逻辑，正式视频由独立脚本生成；首周不依赖在线账号。

### 5.3 评估与可视化

单独实现 `scripts/evaluate.py`、`plot_results.py` 和 `make_demo.py`。所有图来自已保存的数据，不手工编造趋势线或只截取好看的成功回合。

## 6. 实验设计：小而完整

### 6.1 最低对照组

| 组别 | 设置 | 用途 |
| --- | --- | --- |
| Random | 合法动作范围内均匀采样 | 检查任务与学习收益 |
| TD-MPC2 | 同一训练权重，`mpc=true` | 主方法 |
| Policy only | 同一训练权重，`mpc=false` | 分析关闭在线规划后的变化 |

有余力再加 `iterations=1` 的轻量规划。Policy only 是同一 TD-MPC2 模型内部策略的消融，不是另行训练的 SAC 基线。

每组均用相同的 30 个评估场景，场景种子 101–130。初始杯子和咖啡机位置都需要保存，并核对逐组一致；只写同一个整数种子而不检查任务采样结果不够。训练种子优先 1，有余力再补 2、3，不为多种子牺牲完整展示。

每个回合重新设置环境与控制器随机数，清理规划缓存，首步传入 `t0=True`；学习控制器使用 `eval_mode=True`，不更新参数。规划仍包含采样，应固定 RNG，不能把 `eval_mode=True` 解释为完全无随机性。

### 6.2 指标定义

| 指标 | 定义与用途 |
| --- | --- |
| 环境曾成功率 | 一回合任意一步原环境 `info['success']` 为真；反映是否到过容许区域 |
| 最终成功率 | 最后一步环境成功标志；避免推过头后也当作最终入位 |
| 稳定入位率 | 自定义补充指标：最后连续 20 个外层控制步均满足环境成功条件，且杯子保持直立、未明显离桌 |
| 最终目标距离 | 杯子到目标的三维距离，单位米；与最后一步成功标志一起看 |
| 首次成功步数 | 第一次出现环境成功的外层动作步；失败记为空并报告失败数 |
| 回报 | 整回合环境奖励累计，固定奖励版本与回合长度 |
| 动作计算耗时 | 从输入观测到返回可执行动作的调用耗时，报告均值与 P95，排除渲染、环境推进和写文件 |

稳定入位的“直立”阈值拟定为杯体竖直轴相对世界竖直方向夹角 ≤20°；高度相对 reset 基准上升不超过 2 cm。先核对模型坐标轴和杯子初始高度，再锁定阈值；这是项目定义，不是 Meta-World 官方指标。连续步数是控制步，不写成未经核对的真实秒数。

查阅版本的 Coffee Push v3 中，环境成功判定使用未缩放的杯子到目标距离 ≤0.07 m；奖励计算又包含不同的距离缩放。实施时核对固定提交，不把高奖励自动当作成功，也不把此阈值描述成“毫米级精准入位”。[8]

延迟测量要在计时前后执行 CUDA 同步，并在独立场景预热后重置随机数与规划缓存。视频单独录制。不同模式固定同一 GPU、模型、精度和编译设置。

每回合 CSV 保存：`train_seed, eval_seed, mode, env_version, reward_version, return, success_any, success_final, stable_success, first_success_step, final_distance_m, max_height_delta_m, max_tilt_deg, latency_mean_ms, latency_p95_ms`。另存逐步轨迹：杯子 XYZ、目标 XYZ、TCP XYZ、成功标志与动作耗时。

单训练种子的 30 个场景只能说明该模型在这些场景中的表现，不能替代多次训练的稳定性。多训练种子时先各自汇总场景，再对训练种子统计均值与标准差。

### 6.3 怎样展示结果

1. **首页 GIF：** 固定场景下的训练后推杯，画面叠加方法名、步数、目标距离和成功标志。
2. **对比 MP4：** 随机动作、TD-MPC2、Policy only 三列使用相同初始场景；标注回放速度，长度约 30–60 秒。
3. **学习曲线：** 环境交互步数对回报、成功率；展示评估场景数与训练种子数。
4. **杯子俯视轨迹图：** 标注杯子起点、真实目标中心、容许范围与 TCP 轨迹；明确二维示意与三维成功判据的区别。
5. **距离曲线：** 成功与失败回合的杯子到目标距离随步数变化，解释停滞、推偏、推过头。
6. **耗时对比图与结果表：** 规划是否提高成功率、增加多少计算成本。真实结果无明显差异也如实报告。

失败分类至少包括：未接近杯子、接触后推偏、推过目标、杯子倾倒或明显抬起。保留一个失败视频，不只展示挑选的成功演示。

## 7. 一周执行计划与停止扩展的条件

| 时间 | 重点工作 | 当天交付 | 时间控制 |
| --- | --- | --- | --- |
| Day 1 | 设备检查、源码版本固定、新版环境安装、随机动作和渲染 | 咖啡机场景截图、随机视频、环境依赖记录 | 安装排错超过半天就集中修一个根因，不同时尝试三台机器 |
| Day 2 | 完成适配、验证终止与种子、10k 步训练与加载评估 | 真正 TD-MPC2 动作驱动的运行、CSV、可加载权重 | 到晚间还未闭环，暂停所有图表美化与扩展 |
| Day 3 | 首个 300k 步预算训练、保存中间模型、看学习趋势 | 学习曲线、至少一次正式评估 | 按更新阶段实测吞吐估时，不直接开千万步 |
| Day 4 | 必要时延长主训练；完成三组固定场景评估 | 30 场景原始 CSV、成功率与距离指标 | 优先一个有完整证据的训练种子 |
| Day 5 | 轨迹、稳定入位、失败案例；有余力补训练种子 | 轨迹图、距离图、失败分析 | 取消多种子也不取消主线评估 |
| Day 6 | 导出并排视频、整理首页和报告 | GIF、MP4、结果表、1–2 页报告 | 不做复杂网页、不新增任务 |
| Day 7 | 从干净说明检查复现，整理 GitHub 与简历讲解 | 可展示仓库、权重获取方式、3 分钟讲解 | 所有未完成项明确标注 |

训练预算安排：先测实际更新阶段 `steps/s`，估算 `剩余步数 / steps_per_second`，再留出评估和编译余量。初始预算 300k；总主训练最多预留约 24–36 小时作为一周内的时间上限。若 4060 实测明显超过预算且实验室有已分配资源，再迁移 A6000；不要预先承诺某张卡几小时收敛。

**第 3 天没有学习趋势：** 检查状态是否含真实目标、奖励是否正常、动作方向、回放与梯度是否更新、成功字段是否正确，再决定增加预算。不要同时改网络、奖励、任务难度三件事。

**第 5 天仍没有成功策略：** 停止加实验，保留训练曲线与失败分析。若旧版环境与官方权重已验证可用，可以另加明确标注的“V2 预训练模型演示”；不能把它合并到 V3 自训结果，也不能用随机动作视频替代 TD-MPC2 成果。

一周是集中投入下的实施目标，不是收敛保证。这个接触操作任务比 Reacher 更难，最大的工期风险是环境兼容与学习效率。

## 8. GitHub 最终交付结构

下面是目标结构，当前尚未创建这些实现文件：

```text
tdmpc2-coffee-push/
├── README.md                     # 任务简介、真实 GIF、结果、复现入口
├── LICENSE
├── THIRD_PARTY_NOTICES.md         # TD-MPC2 / Meta-World 归属及许可证
├── .gitignore
├── environment.yml               # 验证后的完整依赖
├── requirements-lock.txt
├── external/                     # 固定提交的源码，建议使用 submodule
│   ├── tdmpc2/
│   └── metaworld/
├── patches/                      # 对上游工厂、训练和日志的必要补丁
├── src/envs/coffee_push.py
├── configs/coffee_push.yaml
├── scripts/
│   ├── check_env.py
│   ├── train.py
│   ├── evaluate.py
│   ├── plot_results.py
│   └── make_demo.py
├── docs/
│   ├── project_plan.md
│   ├── setup.md
│   ├── report.md
│   └── version_manifest.json
├── results/
│   ├── raw/                      # 逐回合与轨迹 CSV
│   ├── figures/
│   └── summary.csv
└── assets/
    ├── demo.gif
    └── demo_poster.png
```

`version_manifest.json` 记录代码提交、环境版本、奖励版本、观测/动作规格、时限、动作重复、训练种子、训练步数、模型大小和硬件。

权重不直接塞入 Git 历史，使用 GitHub Release 或明确的下载位置，并提供 SHA256 和对应配置。README 中的小 GIF 直接可看，完整 MP4 附可用链接。环境缓存、回放数据、账号、密钥、`logs/` 和 `wandb/` 不进入仓库。

保存必要上游补丁及应用步骤；如果使用 submodule，文档要给出递归克隆方式。不要把嵌套源码漏掉，导致别人只拿到空目录。保留第三方版权和许可证，把算法实现与自己的环境适配、实验评估贡献分开说明。

## 9. 完成标准与求职表述

最低完整成果：**Coffee Push 场景 + TD-MPC2 可加载模型 + 一个训练种子 + 三组各 30 场景评估 + 推杯视频 + 学习/轨迹/距离图 + 原始 CSV + 环境与复现说明。** 使用预训练权重的替代版本必须在首页显著注明。

性能目标可以设为最终成功率达到 70% 以上，并明显优于随机动作；这只是项目验收目标，不能提前写成结果。未达标时仍可展示复现过程，但报告需说明差距。严格稳定入位率与环境成功率分别报告。

- [ ] 新版环境能 reset、step、渲染，目标确实可观测。
- [ ] 适配层正确处理截断、终止、动作和 Tensor 类型。
- [ ] 真正完成 TD-MPC2 参数更新、保存、重新加载与评估。
- [ ] 杯子确实主要通过接触推动入位；抓起/倾倒情况有记录。
- [ ] 三组使用一致初始场景，评估期间没有学习。
- [ ] 图表与视频均可追溯到运行配置和原始数据。
- [ ] 报告区分曾成功、最终成功与稳定入位。
- [ ] 单种子结果没有冒充多次训练的稳定性。
- [ ] README 有可见成果、具体安装步骤、真实限制与第三方归属。

完成后可按真实数据填写简历：

> 基于 TD-MPC2 与 Meta-World 完成 Sawyer 机械臂推杯入位仿真项目，实现新版环境适配、训练与独立评估流程；在 [N] 个训练种子、每种子 30 个固定场景下，比较在线规划与策略直接控制，测得最终成功率 [X%]、稳定入位率 [Y%]、动作计算耗时 [Z ms]；提供演示视频、原始结果与可复现代码。

没有完成的指标删除，不填写预期数字。面试应讲清楚：世界模型预测什么、为何每次只执行规划的首动作、接触为何容易推偏、成功判据为何不等同于回报、环境适配改了哪里、为什么这还不能直接部署到真实咖啡机。

## 10. 官方资料与核验来源

查阅日期：2026-10-18。main 分支会变化，实施时固定提交。此文档是项目设计，不是已通过硬件验证的安装手册。

1. [Meta-World 官方任务说明：Push mug](https://github.com/Farama-Foundation/Metaworld/blob/main/docs/benchmark/task_descriptions.md)。
2. [TD-MPC2 原 Meta-World 包装器：V2、状态输入与旧协议](https://github.com/nicklashansen/tdmpc2/blob/main/tdmpc2/envs/metaworld.py)。
3. [Meta-World 当前依赖](https://github.com/Farama-Foundation/Metaworld/blob/main/pyproject.toml)、[官方 MT1 与 Gymnasium 用法](https://github.com/Farama-Foundation/Metaworld/blob/main/README.md)。
4. [TD-MPC2 环境文件与旧 Meta-World 固定提交](https://github.com/nicklashansen/tdmpc2/blob/main/docker/environment.yaml)。
5. [官方 Coffee Push 单任务权重文件](https://huggingface.co/nicklashansen/tdmpc2/blob/main/metaworld/mw-coffee-push-2.pt)。
6. [TD-MPC2 官方仓库：硬件要求、算法与任务](https://github.com/nicklashansen/tdmpc2)。
7. [TD-MPC2 环境工厂](https://github.com/nicklashansen/tdmpc2/blob/main/tdmpc2/envs/__init__.py)、[Tensor 包装器](https://github.com/nicklashansen/tdmpc2/blob/main/tdmpc2/envs/wrappers/tensor.py)。
8. [Coffee Push v3：位置初始化、奖励与成功条件](https://github.com/Farama-Foundation/Metaworld/blob/main/metaworld/envs/sawyer_coffee_push_v3.py)、[Sawyer 基类与动作规格](https://github.com/Farama-Foundation/Metaworld/blob/main/metaworld/sawyer_xyz_env.py)。
