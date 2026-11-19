# 推杯入位混合控制演示

[返回项目首页](../../../README.md)

**2026-11-19 · 场景 210 · 250000 步权重 · 单场景演示**

[观看完整视频](recording/hybrid_demo.mp4) · [逐步轨迹](recording/trajectory.csv) · [机器可读结果](recording/summary.json) · [复现脚本](../../scripts/export_hybrid_demo.py)

![推杯过程关键帧](recording/preview.png)

这份演示使用 250000 步 TD-MPC2 权重和场景 210。前 40 步由 TD-MPC2 提供动作，并限制接近高度、动作幅值和动作变化；后续接触、推杯、撤离使用显式笛卡尔位置参考。**接触阶段主要依赖规则控制，不能将本视频作为纯 TD-MPC2 的成功案例，也不能据此推断测试集成功率。**

## 文件

- `recording/hybrid_demo.mp4`：全部 501 帧，含初始帧及 500 个控制步；叠加混合控制、阶段、水平误差和倾角标注。
- `recording/summary.json`：权重校验和、控制方式、控制步数及物理指标。
- `recording/trajectory.csv`：逐步的实际执行动作、MPC 原始建议（仅接近阶段，其余为空值）、阶段、杯子/目标/TCP 坐标、姿态和稳定指标。
- [`scripts/export_hybrid_demo.py`](../../scripts/export_hybrid_demo.py)：可复现导出脚本，已放在项目的 `scripts/` 下。
- `recording/settings.json`：该轮训练的环境与算法设置；`checkpoint_metadata.json` 保存所用权重的训练步数和校验和。权重本身从 [Release](https://github.com/Huangyi127/TD-MPC2-/releases/tag/coffee-push-approach-settle-300k) 下载。

## 控制过程

1. 前 40 步执行受高度、幅值与变化率约束的 TD-MPC2 接近动作。
2. 显式参考引导 TCP 到杯子后方 5.5 cm、杯底参考位置上方 14 cm，再降低至上方 2.5 cm 接触高度。参考使用仿真真值，尚未包含视觉估计误差。
3. 闭合夹爪作为推杆，沿杯子到目标的水平方向缓慢推动。XYZ 命令范数上限为 0.15，靠近目标继续缩小；该值为归一化动作，不是米每秒。动作各分量单步变化不超过 0.045。
4. 倾角超过 10°时将水平参考退至杯后 3.5 cm，减少持续挤压。4 维动作接口只能调 XYZ 和夹爪，不能直接指定末端姿态；因此这是杯体倾斜反馈保护，而非末端姿态控制。
5. 水平误差小于 1.8 cm 且倾角小于 10°时触发撤离：向后移 4.5 cm、向上移 1.5 cm，随后张开夹爪并抬高 12 cm，保持到回合结束。

控制参数在脚本中固定。它们针对该场景经过验证，尚未经过独立多场景测试。

## 复现

在原 Ubuntu 项目的 `tdmpc2-reacher-lab` 目录运行（激活已安装依赖的环境，保留官方源码和训练权重）：

```bash
conda activate coffee-tdmpc2
python -u scripts/export_hybrid_demo.py \
  --run approach_settle_300k_s1 \
  --seed 210 --height 0.025 --cap 0.15 --video \
  --output "$HOME/coffee_hybrid_demo_$(date +%Y%m%d_%H%M%S)"
```

脚本读取 `settings.json`、`checkpoints/best.pt` 和 `best.json`，核对权重 SHA256，使用锁定的官方源码默认值和保存的训练设置重建模型配置。当前验证权重 SHA256 为 `5c45263c885e605204c60cc55390f99900d89804e5940c8ef8c4c497216c3f87`。

视频采用 40 FPS，控制周期为 0.0125 s，完整 500 步相当于 6.25 s 仿真时间，视频播放约 12.525 s，即约半速播放，未删除或插值任何控制帧。

## 已验证结果

非渲染验证与完整视频录制得到一致的物理指标：

| 指标 | 数值 |
|---|---:|
| 全程最大杯体倾角 | 2.127° |
| 最终水平误差 | 1.745 cm |
| 最终杯体倾角 | 0.061° |
| 最终线速度 | 0.000606 m/s |
| 最终角速度 | 0.0332 rad/s |
| 最长连续稳定时长 | 233 步，约 2.91 s 仿真时间 |
| 最后连续 50 步稳定 | 是 |
| 入目标区域后离开次数 | 0 |

稳定条件沿用训练工程：水平误差 ≤2.5 cm、相对初始高度偏差 ≤1.5 cm、倾角 ≤15°、滤波线速度 ≤0.03 m/s、滤波角速度 ≤0.5 rad/s。实际文件中的 `summary.json` 为最终核对依据。
