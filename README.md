# TD-MPC2 机械臂推杯入位

基于 TD-MPC2 与 Meta-World，规划实现将杯子推到咖啡机下方目标区域的单任务仿真项目。

已新增 Coffee Push V3 环境接口、官方 TD-MPC2 训练入口、本地日志、权重保存与独立评测。先完成短训练验证，再开始正式训练；尚无机器人任务训练成功率结果。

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

若已配置 GitHub SSH 公钥，也可使用 `git@github.com:Huangyi127/TD-MPC2-.git` 克隆。

开始工作前运行 `git pull --ff-only`；完成修改后检查差异，使用 `git add`、`git commit`、`git push` 上传，再到另一台电脑拉取。私有仓库需在 Ubuntu 单独认证。
