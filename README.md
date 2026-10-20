# TD-MPC2 机械臂推杯入位

基于 TD-MPC2 与 Meta-World，规划实现将杯子推到咖啡机下方目标区域的单任务仿真项目。

当前已整理项目规划与双端同步说明，尚未实现训练代码或产生实验结果。

- [项目说明](tdmpc2-reacher-lab/README.md)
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
