# Windows / Ubuntu 双端 Git 同步

## 当前目录关系

Git 仓库根目录是 `TD-MPC2复现`，项目在其中的 `tdmpc2-reacher-lab/`。沿用这个现有仓库，不在项目子目录重复 `git init`。克隆后同样会有一层项目子目录。

目前仓库包含项目规划；代码、配置与训练脚本将在实现后加入。Git 只同步已经提交并推送的文件，不会自动同步编辑中的内容。

## Ubuntu 首次获取

远程仓库：[GitHub · Huangyi127/TD-MPC2-](https://github.com/Huangyi127/TD-MPC2-)。Ubuntu 配置好 GitHub SSH 公钥后执行：

```bash
mkdir -p ~/projects
cd ~/projects
git clone git@github.com:Huangyi127/TD-MPC2-.git tdmpc2-workspace
cd tdmpc2-workspace/tdmpc2-reacher-lab
code .
```

`code .` 适用于已经配置 VS Code 的 WSL；远程 Ubuntu 服务器也可在 Windows 的 VS Code 中通过 Remote-SSH 打开此目录。

克隆后运行：

```bash
git remote -v
git branch --show-current
git status
```

私有仓库需要在 Ubuntu 单独认证。HTTPS 使用服务商支持的令牌/凭据助手，SSH 使用已经登记到相应账号的 SSH 公钥。Windows 的 Git 登录不会自动复制到 Ubuntu。不要把令牌写到仓库 URL、脚本或 Markdown 中，也不要提交私钥。

克隆前可用 `ssh -T git@github.com` 检查 SSH 认证。成功时 GitHub 会显示已认证的用户名，并说明不提供 Shell；此测试可能以非零退出码结束，以认证消息为准。若提示 `Permission denied (publickey)`，需要将 Ubuntu 的 SSH 公钥添加到 [GitHub SSH keys 设置](https://github.com/settings/keys)。只添加 `.pub` 公钥，私钥保留在原机器。

若采用 HTTPS 认证，也可使用 `git clone https://github.com/Huangyi127/TD-MPC2-.git tdmpc2-workspace` 获取同一个仓库；私有仓库仍需配置自己的 GitHub 凭据。

Ubuntu 第一次提交前设置作者身份；引号中的文字替换为自己的信息：

```bash
git config user.name "你的 Git 用户名"
git config user.email "你的提交邮箱"
```

以上不加 `--global`，仅影响当前仓库；需要保护邮箱时可使用平台提供的隐私邮箱。

## 日常工作：开始前拉取，结束后推送

Windows 和 Ubuntu 两边采用相同流程。下列示例从克隆后的仓库根目录执行。

开始前确认工作区干净：

```bash
git status
git pull --ff-only
```

完成一个小改动后，先检查再提交。以下文件名是示例，替换为本次实际修改的文件：

```bash
git diff
git add tdmpc2-reacher-lab/README.md
git diff --cached
git commit -m "docs: update project instructions"
git push
```

新代码文件也需要 `git add`。在另一台机器上开始工作前，再运行 `git pull --ff-only`。优先遵循“Windows 推送完成 → Ubuntu 拉取并修改 → Ubuntu 推送完成 → Windows 拉取”，避免两台机器同时修改同一段代码。

如果你已经在 `tdmpc2-reacher-lab/` 子目录中，Git 命令仍然可用，但 `git add` 路径应改为相对于当前目录，例如 `git add README.md`。

## 未提交修改或提交分叉时

- 工作区有修改：先完成并提交本次工作，或者明确暂存修改；不要为了拉取运行 `git reset --hard`。
- 已经两端各有新提交，`--ff-only` 会停止，这是保护措施。先 `git fetch`，再看 `git log --oneline --graph --all -12`。
- 对尚未推送的本地提交，可在工作区干净时使用 `git pull --rebase`。冲突时逐个编辑，`git add` 后 `git rebase --continue`；不确定时用 `git rebase --abort` 回到操作前。
- 不用 `git push --force` 处理普通同步问题。

## 哪些内容通过 Git 同步

同步：代码、配置、Markdown、小型 CSV、图表及版本清单。`.gitattributes` 为 Python、Shell 和配置文件使用 LF 换行，减少 Windows / Ubuntu 差异。

忽略：Python 环境、缓存、训练日志、回放、数据集、模型权重、MP4 和本机凭据。依赖环境需要在 Ubuntu 按环境文件重新安装，不复制 Windows 的虚拟环境。

权重和完整视频通过 `scp`、独立存储或平台 Release 传输。若新增第三方源码目录，应明确采用固定提交的 submodule 或保留许可证的代码副本，不要直接留下一个未登记的嵌套 Git 仓库。

## 同步成功的判据

两端完成 push / pull 后，分别执行：

```bash
git rev-parse HEAD
git status
```

提交哈希一致、工作区干净，说明已跟踪文件同步到同一个版本；被忽略的训练文件不在同步范围内。
