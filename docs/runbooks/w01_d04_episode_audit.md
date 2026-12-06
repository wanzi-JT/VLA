# W01-D04：LeRobot 单条 episode 只读审计

状态：**待真实数据实测**。本机未找到获准使用的 LeRobot 数据集，且当前会话连接服务器超时。不要把实验室 VLA 的历史文档统计或 Day 3 的 `recorded_obs.npz` 当作本轮 episode 验收。

## 目标与原理

一条 episode 是连续录制片段。LeRobot 的 `meta/info.json` 给出版本、帧率、特征和数据文件路径；`meta/episodes` 给出片段长度及所在 Parquet 文件；Parquet 每行对应一个时刻的 `observation.state` 与 `action`。50 帧动作块从起点 `t` 取 `action[t:t+50]`，必须保持同一 episode 且时间连续。末尾不足 50 帧的起点不能被算作完整训练窗口。

审计脚本只读元数据和数值列，不读图像字节或视频帧，不加载模型。它输出字段类型、18 维形状、有限值、帧号连续性、时间差与 50 帧边界。相机**名称与声明格式**来自元数据；视觉内容、颜色顺序及视频逐帧对齐须另行检查，不能由元数据推断。

## 服务器上执行

先确认所选数据集已获准使用，并找到包含 `meta/info.json` 的根目录。若环境已安装 `numpy` 与 `pyarrow`，使用该环境的 Python；不要为本项修改已有训练环境或安装依赖。以下占位路径须替换成实际路径。

```bash
test -f '<DATASET_ROOT>/meta/info.json' && echo DATASET_FOUND
<PYTHON> -c 'import numpy, pyarrow; print("AUDIT_DEPS_OK", numpy.__version__, pyarrow.__version__)'
<PYTHON> scripts/audit_lerobot_episode.py '<DATASET_ROOT>' --episode <EPISODE_ID> --horizon 50 \
  --norm-stats '<CHECKPOINT_ROOT>/assets/training_dataset/norm_stats.json'
```

**目的与预期**：第一行确认数据集身份；第二行确认现有环境能只读解析 Parquet；第三行打印 JSON 审计摘要。若数据集版本、列名或依赖不匹配，保留报错并停止，不改写原数据。保存脚本 SHA-256、`meta/info.json` SHA-256、命令与退出码；输出中的绝对路径不要上传。

## 验收记录

将脱敏结果另存 `docs/logs/server/w01_d04_<YYYYMMDD-HHMM>.md`，至少记录：

| 项目 | 判定 |
| --- | --- |
| 数据身份 | 根目录代号、LeRobot 版本、`info.json` SHA-256、episode 编号与元数据长度 |
| 相机 | 三个特征键及声明的 shape/dtype；视频或嵌入图像的实际读取方式 |
| 数值列 | `observation.state`、`action` 原始列类型与 `(N,18)` 形状、有限值、18 维顺序和单位的来源 |
| 时间 | 声明 FPS、timestamp 差值范围/中位数、非递增和偏离 1/FPS 的次数、frame_index 跳号次数 |
| 动作块 | 第一个和最后一个完整 50 帧窗口的边界；是否存在段尾填充或跨 episode 取样 |
| 归一化 | 实际 OpenPI `norm_stats.json` SHA-256 和 state/actions 各统计长度；它与 `meta/stats.json` 的用途区别 |
| 未确认 | 训练图像颜色顺序、帧内容与时间对齐、权重对应的数据版本及训练窗口筛选规则 |

仅当**真实 episode 被读取**、上述必需字段有实测证据且 50 帧边界核对通过时，才能把 W01-D04 标为 `DONE`。若时间跳变、维度不符或统计文件不匹配，记录 `FAIL` 和原始错误。不要上传 Parquet、MP4、原始图像、动作值、机器人地址或凭据。

## 需要人工理解的两处

1. `fps=30` 意味着理想相邻帧间隔约 `1/30 s`。脚本的 25% 偏差计数只是发现异常的筛查指标，不能单凭它证明相机与关节绝对同步。
2. `meta/stats.json` 描述 LeRobot 数据集统计；目标权重实际使用的归一化文件是 checkpoint 下的 `assets/training_dataset/norm_stats.json`。两者不能因为都叫“统计”就互换。
