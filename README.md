# VLA：基于 π₀.₅ 的 RECAP 复现

本仓库保存个人项目的计划、代码（后续加入）和可分享的验收记录。上游 OpenPI 位于独立 checkout；完整 checkpoint、原始录制样本、机器人配置和凭据不进入 Git。W01-D03 已完成服务器离线推理复验，W01-D04 已完成单条 18 维 LeRobot episode 审计，记录见 `docs/logs/server/`。下一步先核对数据划分、任务文本与外部 AV1 视频读取器，再准备训练冒烟。研究目标是 RECAP-inspired reproduction，不将其称作官方 π*₀.₆ 实现。

## 从这里开始

- [总体计划](PROJECT_PLAN.md) · [当前进度](PROGRESS.md) · [协作约定](AGENTS.md)
- [双机同步规则](docs/sync_workflow.md)：本机和服务器如何交接文件、哪些内容不能上传
- [Day 3 服务器离线推理清单](docs/runbooks/w01_d03_server_inference.md) · [Day 3 运行记录（2026-12-05）](docs/logs/server/w01_d03_lychee_v4_mix_20000_20261205-2156.md)
- [Day 4 服务器 episode 审计记录（2026-12-06）](docs/logs/server/w01_d04_20261206-1643.md)
- [Day 4 episode 数据审计清单](docs/runbooks/w01_d04_episode_audit.md) · [只读审计脚本](scripts/audit_lerobot_episode.py)
- [Day 5 服务器单样本加载清单](docs/runbooks/w01_d05_sample_preflight.md) · [只读检查脚本](scripts/check_d05_sample.py)
- [服务器交接清单](docs/server/handoff.md) · [2026-12-04 服务器信息](docs/server/information_2026-12-04.md)
- [输入契约](docs/input_contract.md) · [OpenPI 固定版本](docs/openpi_upstream.md) · [环境报告](docs/environment.md)
- [技术决策](docs/decisions.md) · [每日记录](docs/logs/)

## 目录约定

```text
docs/                       计划执行所需的人可读文档
  runbooks/                 按步骤执行的操作与验收清单
  server/                   服务器交接报告及原始交付文档
  logs/                     每日进度；服务器新运行记录放 logs/server/
evidence/                   已脱敏、可核对的小型证据
  server/YYYY-MM-DD/        服务器运行日志摘录
  checkpoint-manifests/     checkpoint 身份清单；不是可加载的权重
```

仓库根目录只保留入口文件。后续算法代码按 [总体计划](PROJECT_PLAN.md) 放入 `src/recap/`，配置、脚本、测试与实验摘要分别放入 `configs/`、`scripts/`、`tests/`、`experiments/`；目前 `scripts/` 仅有 Day 4 只读审计工具，其他目录按任务需要创建。
