# TD-MPC2 机械臂推杯入位

基于 TD-MPC2 与 Meta-World，规划实现将杯子推到咖啡机下方目标区域的单任务仿真项目。

已完成 Coffee Push V3 环境适配、TD-MPC2 训练与仿真评测。训练改进过程、结果和限制见[最终实验报告](tdmpc2-reacher-lab/FINAL_REPORT.md)。

### 最新视频：混合控制推杯入位

[观看视频](tdmpc2-reacher-lab/demos/hybrid_scene210/recording/hybrid_demo.mp4) · [控制方式、指标与 Ubuntu 复现说明](tdmpc2-reacher-lab/demos/hybrid_scene210/README.md)

![混合控制演示关键帧](tdmpc2-reacher-lab/demos/hybrid_scene210/recording/preview.png)

场景 210，25 万步权重：全程最大倾角 2.13°、最终水平误差 1.74 cm，最后连续 233 步稳定。**这是混合控制演示：前 40 步使用受约束的 TD-MPC2 动作，后 460 步主要使用规则完成接触推杯和撤离；不能当作纯模型成功率或泛化能力的证明。**

- [项目说明](tdmpc2-reacher-lab/README.md)
- [训练入门：安装、短训练、评测与视频](tdmpc2-reacher-lab/docs/训练入门.md)
- [详细执行计划](tdmpc2-reacher-lab/docs/执行计划.md)
- [Windows / Ubuntu Git 同步指南](tdmpc2-reacher-lab/docs/git_sync.md)

## Ubuntu 获取项目

```bash
mkdir -p ~/projects
cd ~/projects
git clone https://github.com/Huangyi127/TD-MPC2-.git tdmpc2-workspace
cd tdmpc2-workspace/tdmpc2-reacher-lab
code .
```

