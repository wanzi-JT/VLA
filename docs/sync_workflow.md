# 本机与服务器的 Git 同步约定

本仓库唯一远端是 `wanzi-JT/VLA`；实验室 `SCAU-Smart-Orchard-Lab-402/VLA` 是另一项目工作树。个人仓库主要同步**代码、文档和脱敏证据**。服务器上的完整 checkpoint、原始图像/视频/NPZ、数据集、机器人地址与凭据留在获准存储位置，不通过 GitHub 传输。`evidence/checkpoint-manifests/` 只用于标识权重，不能当作权重加载。

## 文件放在哪里

| 来源 | 放入仓库 | 留在机器上 |
| --- | --- | --- |
| 本机开发 | `src/recap/`（后续）、`docs/logs/YYYY-MM-DD.md`、`docs/decisions.md`、`PROGRESS.md` | 本机虚拟环境、缓存、下载的上游 checkout |
| 服务器运行 | `docs/logs/server/YYYY-MM-DD.md` 或 `docs/logs/server/<run-id>.md`；必要的脱敏日志摘录放 `evidence/server/YYYY-MM-DD/` | checkpoint、原始录制数据、完整控制日志、机器人配置 |
| 权重身份 | `evidence/checkpoint-manifests/<名称>/` 中的小型校验文件与说明；明确写出缺失分片数 | 大参数分片和导出包 |
| 服务器交接 | `docs/server/` 中的 Markdown 报告和获准共享的原始交付文档 | 账号、令牌、内部地址、私有配置 |

每一轮服务器验收记录固定写：**时间与时区、主机（可脱敏）、实际入口及 SHA、checkpoint 名称/路径及清单 SHA、样本/归一化 SHA、输入输出 shape/dtype、命令及退出码、耗时、GPU 占用、PASS/FAIL/BLOCKED、未确认项**。模板见 [Day 3 清单](runbooks/w01_d03_server_inference.md)。不要把旧日志复制成新一轮的验收结果。

## 同步顺序

在准备编辑的机器上，先确认仓库身份和工作区：

```bash
git remote -v
git status --short --branch
git pull --ff-only origin main
```

预期远端是 `wanzi-JT/VLA`，拉取后工作区仍可解释。若本地有未提交修改或 `--ff-only` 拒绝合并，先保留改动并检查 `git log --oneline --left-right main...origin/main`；不要 `reset --hard`、强推或直接覆盖文件。同一份文档尽量由一台机器编辑，另一台只拉取；服务器结果优先写新的运行记录，不改写历史记录。

提交前只暂存本轮需要的路径，再核对：

```bash
git add docs/logs/server/2026-12-05.md
git diff --cached --name-status
git diff --cached --check
git commit -m 'docs: record server inference run'
git push origin main
```

上面的 `2026-12-05.md` 是示例，应换成本轮实际文件名。若本轮还有经脱敏的日志摘录，可显式 `git add` 其实际路径。不要使用 `git add .` 来收集服务器目录；先看暂存清单，确认没有权重分片、NPZ、视频、内网地址或凭据。推送只在当前任务已获授权时执行。

另一台机器在开始下一项工作前执行 `git pull --ff-only origin main`，对照 `PROGRESS.md` 与 `docs/logs/` 继续。Git 只同步项目记录；完整权重需另行传输并按 49 项 SHA-256 清单核验。
