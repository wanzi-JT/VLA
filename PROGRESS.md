# RECAP 复现进度

更新时间：2026-12-06（Asia/Shanghai）。项目主仓库：`wanzi-JT/VLA`。

| ID | 任务 | 状态 | 验收证据与边界 |
| --- | --- | --- | --- |
| W01-D01 | 开发环境与权限盘点 | DONE | `docs/environment.md`、`docs/server/handoff.md`；服务器输出由用户提供。目标权重配置、归一化维度和服务器源码版本仍 UNKNOWN，留待 D03 验证。 |
| W01-D02 | 独立工程与版本固定 | DONE | 独立 OpenPI 副本固定于 `215abfb217dbac7d5f1273282331b9b1866c0479`，两个子模块固定；隔离 Python 3.11.18 虚拟环境已创建；个人仓库、计划及协作记录已建立。见 `docs/openpi_upstream.md` 与当日日志。 |
| W01-D03 | 离线推理 | DONE（2026-12-05） | 目标权重 `lychee_v4_mix_20000` 已在服务器 A4000 复验：加载路径、`DIMS 18/18`、49/49 SHA-256、`actions (50,18)` 有限值、`robot_commands_sent=0`、退出码 0。记录与证据见 `docs/logs/server/w01_d03_lychee_v4_mix_20000_20261205-2156.md`、`evidence/server/2026-12-05/`。训练 prompt 与关节单位已于 2026-12-06 确认；dtype（actions float64、raw_actions float32）与峰值显存（12203 MiB）已实测；目标权重实际训练数据的颜色顺序与版本绑定仍待核对。 |
| W01-D04 | 数据审计 | DONE（2026-12-06） | 服务器导出的单条 18 维 LeRobot v3 episode：1315 帧 / 30 fps / state 与 action 均 `(1315,18)` 且有限 / 无跳帧 / 1266 个完整 50 帧窗口；三路 AV1 视频存在，RGB 与夹爪事件对齐仅抽样核验。本机核对上传 JSON 与记录一致。见 `docs/logs/server/w01_d04_20261206-1643.md`、`evidence/server/2026-12-06/w01_d04_audit_18d.json`。该导出尚无 train/validation/test 划分，不能据此推断目标权重的训练数据版本。 |
| W01-D05 | 训练冒烟 | IN_PROGRESS（只读预检） | 已增加外部 AV1 视频单样本检查脚本与服务器清单；真实服务器运行 **NOT RUN**。数据划分、任务文本来源、权重训练数据版本和 OpenPI 训练 DataLoader 接入仍待核对；未启动训练。 |
| W01-D06 | 论文公式映射 | TODO | 尚未开始。 |
| W01-D07 | 周复盘 | TODO | 尚未开始。 |

## 当前边界

本机 `df` 检查时约有 350 GB 可用；`quota` 命令不存在，个人磁盘配额 UNKNOWN。Day 2 的虚拟环境目前没有第三方发行包；本机 shell 的 `PYTHONPATH` 指向 ROS Noetic，后续运行 OpenPI 时需清除。2026-12-05 服务器端已用目标权重完成一次离线推理复验（PASS）；2026-12-06 服务器端完成单条 18 维 episode 审计（PASS）。新导出数据的任务文本为 `pick the lichi`，此前确认的训练提示词为 `Pick a lychee and place it into the basket.`；两者关系、目标权重对应的数据版本与划分仍待核对。新导出的三路图像是外部 AV1 视频，而实验室 VLA 的 `LeRobotV3Images` 读取器明确要求 Parquet 内嵌图像；Day 5 必须先选定兼容读取器或转换方案。这些结果不代表训练、真机或采摘能力通过。

## 下一步：W01-D05 训练冒烟前核对

1. 只读确认用于少步训练的数据版本、来源、使用许可与 train/validation/test 划分；这次单条导出没有划分信息，不能把 1266 个重叠窗口当作独立样本或验证集。
2. 核对任务文本由数据集还是配置提供，解释 `pick the lichi` 与已确认训练提示词的差异；确认目标权重的训练配置与数据版本绑定，不能只凭 18 维归一化长度判断匹配。
3. 选定支持 LeRobot v3 外部 AV1 视频的训练读取路径，并做一条样本的只读加载验证：三路图像、18 维 state、50×18 action、prompt、无跨 episode 或段尾填充。当前实验室 VLA 的 `src/openpi/training/lerobot_v3_images.py` 仅接受内嵌图像。
   服务器执行说明见 `docs/runbooks/w01_d05_sample_preflight.md`；它验证单样本组装，不等于 OpenPI 训练读取器已经接通。
4. 上述条件通过后，再准备独立输出目录、有限步训练配置和 GPU 空闲检查；训练启动须按项目协作约定另行确认。记录 batch size、loss、峰值显存、耗时和 checkpoint 重载结果。
