# RECAP 复现进度

更新时间：2026-12-05（Asia/Shanghai）。项目主仓库：`wanzi-JT/VLA`。

| ID | 任务 | 状态 | 验收证据与边界 |
| --- | --- | --- | --- |
| W01-D01 | 开发环境与权限盘点 | DONE | `docs/environment.md`、`docs/recap_server_handoff_cn.md`；服务器输出由用户提供。目标权重配置、归一化维度和服务器源码版本仍 UNKNOWN，留待 D03 验证。 |
| W01-D02 | 独立工程与版本固定 | DONE | 独立 OpenPI 副本固定于 `215abfb217dbac7d5f1273282331b9b1866c0479`，两个子模块固定；隔离 Python 3.11.18 虚拟环境已创建；个人仓库、计划及协作记录已建立。见 `docs/openpi_upstream.md` 与当日日志。 |
| W01-D03 | 离线推理 | IN_PROGRESS | 输入契约见 `docs/input_contract.md`，合成 shape/dtype 检查通过；GitHub 新交付日志记录目标权重 `JAX_GPU_PASS`，两份统计文件和 9 个 manifest 文件本机哈希通过。完整权重缺 40 个数据分片，未在本机复现推理；训练 prompt、颜色顺序等仍待核对。 |
| W01-D04 | 数据审计 | TODO | 依赖获准使用的数据样本。 |
| W01-D05 | 训练冒烟 | TODO | 依赖数据、环境、算力许可；未启动训练。 |
| W01-D06 | 论文公式映射 | TODO | 尚未开始。 |
| W01-D07 | 周复盘 | TODO | 尚未开始。 |

## 当前边界

本机 `df` 检查时约有 350 GB 可用；`quota` 命令不存在，个人磁盘配额 UNKNOWN。Day 2 的虚拟环境目前没有第三方发行包；本机 shell 的 `PYTHONPATH` 指向 ROS Noetic，后续运行 OpenPI 时需清除。尚未安装 OpenPI 依赖，也未用目标 `lychee_v4_mix_20000` 完成推理。Day 1 的未知项不自动视为兼容性验收。后续安装、训练、推理和远端推送按计划分别处理。
