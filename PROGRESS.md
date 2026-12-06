# RECAP 复现进度

更新时间：2026-12-06（Asia/Shanghai）。项目主仓库：`wanzi-JT/VLA`。

| ID | 任务 | 状态 | 验收证据与边界 |
| --- | --- | --- | --- |
| W01-D01 | 开发环境与权限盘点 | DONE | `docs/environment.md`、`docs/server/handoff.md`；服务器输出由用户提供。目标权重配置、归一化维度和服务器源码版本仍 UNKNOWN，留待 D03 验证。 |
| W01-D02 | 独立工程与版本固定 | DONE | 独立 OpenPI 副本固定于 `215abfb217dbac7d5f1273282331b9b1866c0479`，两个子模块固定；隔离 Python 3.11.18 虚拟环境已创建；个人仓库、计划及协作记录已建立。见 `docs/openpi_upstream.md` 与当日日志。 |
| W01-D03 | 离线推理 | DONE（2026-12-05） | 目标权重 `lychee_v4_mix_20000` 已在服务器 A4000 复验：加载路径、`DIMS 18/18`、49/49 SHA-256、`actions (50,18)` 有限值、`robot_commands_sent=0`、退出码 0。记录与证据见 `docs/logs/server/w01_d03_lychee_v4_mix_20000_20261205-2156.md`、`evidence/server/2026-12-05/`。训练 prompt 与关节单位已于 2026-12-06 确认；dtype（actions float64、raw_actions float32）与峰值显存（12203 MiB）已实测；颜色顺序训练端仍待补。 |
| W01-D04 | 数据审计 | DONE（2026-12-06） | 18 维 LeRobot episode 审计通过（具身智能数据平台导出，勾选头部关节）：`lerobot_dataset_20261206_163959.tar`（源 MCAP `Tron2_2026-11-19_17-54-45`），1315 帧 / 30 fps / `(1315,18)` 有限值 / 1266 个完整 50 帧窗口 / 时间戳严格 1/30。记录与证据见 `docs/logs/server/w01_d04_20261206-1643.md`、`evidence/server/2026-12-06/`。数据版本/划分仍 UNKNOWN；训练端颜色（RGB）与帧对齐已于 2026-12-06 抽样核验。 |
| W01-D05 | 训练冒烟 | TODO | 依赖数据、环境、算力许可；未启动训练。 |
| W01-D06 | 论文公式映射 | TODO | 尚未开始。 |
| W01-D07 | 周复盘 | TODO | 尚未开始。 |

## 当前边界

本机 `df` 检查时约有 350 GB 可用；`quota` 命令不存在，个人磁盘配额 UNKNOWN。Day 2 的虚拟环境目前没有第三方发行包；本机 shell 的 `PYTHONPATH` 指向 ROS Noetic，后续运行 OpenPI 时需清除。2026-12-05 服务器端已用目标权重完成一次离线推理复验（PASS）；训练 prompt（`Pick a lychee and place it into the basket.`）与关节/夹爪单位已于 2026-12-06 确认（SDK 指南 + 客户端代码），dtype（actions float64、raw_actions float32）与峰值显存（12203 MiB）已实测；相机颜色顺序的训练端与权重导出记录仍未核实。2026-12-06 已完成 W01-D04 的 18 维 episode 审计（PASS）；31→16→18 三次导出说明平台布局映射必须显式包含夹爪与头部。这不代表训练、真机或采摘能力通过。后续安装、训练和远端推送分别处理。
