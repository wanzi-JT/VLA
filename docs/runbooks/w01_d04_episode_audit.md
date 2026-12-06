# W01-D04：LeRobot 单条 episode 只读审计

状态：**已完成（2026-12-06 16:39，PASS）**。本轮在服务器读取 18 维 LeRobot episode，记录见 [w01_d04_20261206-1643.md](../logs/server/w01_d04_20261206-1643.md)。不要把实验室 VLA 的历史文档统计或 Day 3 的 `recorded_obs.npz` 当作本轮 episode 验收。

## 目标与原理

一条 episode 是连续录制片段。LeRobot 的 `meta/info.json` 给出版本、帧率、特征和数据文件路径；`meta/episodes` 给出片段长度及所在 Parquet 文件；Parquet 每行对应一个时刻的 `observation.state` 与 `action`。50 帧动作块从起点 `t` 取 `action[t:t+50]`，必须保持同一 episode 且时间连续。末尾不足 50 帧的起点不能被算作完整训练窗口。

审计脚本只读元数据和数值列，不读图像字节或视频帧，不加载模型。它输出字段类型、18 维形状、有限值、帧号连续性、时间差与 50 帧边界。相机**名称与声明格式**来自元数据；视觉内容、颜色顺序及视频逐帧对齐须另行检查，不能由元数据推断。

## 服务器上执行

按文末“服务器端逐项执行清单”的 A–E 步骤操作。所有变量和数据集路径都需在服务器上按实际情况填写；不修改已有训练环境或安装依赖。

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

## 服务器端逐项执行清单（2026-12-06 补充）

以下命令只读数据集，不加载权重参数、不运行训练、不连接机器人。`D4_*` 是本次专用变量；请把示例路径换成服务器上的真实路径。每步先核对预期，再继续下一步。

### A. 确认个人仓库与脚本版本

**目的**：只在 `wanzi-JT/VLA` 个人仓库执行本清单，并记录可复现的脚本版本。

```bash
D4_REPO_DIR=/path/to/your/wanzi-JT-VLA-checkout
cd "$D4_REPO_DIR"
git remote -v
git status --short --branch
git pull --ff-only origin main
git rev-parse HEAD
sha256sum scripts/audit_lerobot_episode.py
```

**预期**：远端为 `wanzi-JT/VLA`，能看到本清单及脚本。若本地有改动或 `--ff-only` 失败，先记录现状，不使用 `reset --hard`；不要在实验室 `tron2_a4000_jax` 或厂家目录执行 Git 操作。

若服务器上还没有个人仓库，可运行 `git clone git@github.com:wanzi-JT/VLA.git ~/VLA-wanzi-JT`，然后把 `D4_REPO_DIR` 设为 `/home/lizhi/VLA-wanzi-JT`；不要克隆进已有实验室工程。

### B. 找到获准数据集并检查现有依赖

**目的**：选一条至少 50 帧的真实 LeRobot episode。数据集根目录应直接包含 `meta/info.json`；不要用 Day 3 的 `recorded_obs.npz` 代替。

```bash
find /home/lizhi /data -maxdepth 6 -type f -path '*/meta/info.json' 2>/dev/null | head -30
D4_DATASET_DIR=/path/to/approved_lerobot_dataset
D4_EPISODE_ID=0
D4_PYTHON=/path/to/existing/env/bin/python
test -f "$D4_DATASET_DIR/meta/info.json" && echo DATASET_FOUND
"$D4_PYTHON" -c 'import numpy, pyarrow; print("AUDIT_DEPS_OK", numpy.__version__, pyarrow.__version__)'
```

**预期**：输出 `DATASET_FOUND` 和 `AUDIT_DEPS_OK`。`D4_EPISODE_ID=0` 只是示例，依据所选数据集实际编号修改。若没有依赖，记 `BLOCKED: dependency unavailable`，不要修改训练环境或安装包。

### C. 运行只读 episode 审计

**目的**：取得版本、帧率、相机特征与存储方式、数值列 shape、时间差、完整 50 帧窗口边界和目标归一化文件身份。

```bash
D4_NORM_STATS=/home/lizhi/tron2_a4000_jax/checkpoint/lychee_v4_mix_20000/assets/training_dataset/norm_stats.json
"$D4_PYTHON" scripts/audit_lerobot_episode.py "$D4_DATASET_DIR" \
  --episode "$D4_EPISODE_ID" --horizon 50 --norm-stats "$D4_NORM_STATS"
```

**预期**：JSON 中 `state_shape` 与 `action_shape` 均为 `[N,18]`，`state_all_finite`、`action_all_finite`、`episode_length_matches_metadata` 为 `true`；连续段的 `frame_step_nonunit` 和 `timestamp_nonincreasing` 为 0；首尾 50 帧窗口均存在。`camera_features` 应有三路相机，`camera_storage` 应显示视频文件或嵌入列存在。`normalization.sha256` 对目标权重应是 `7d4223a3399b62e7ecb1d93d2e468958514a5077523e9d029354a301481efe61`，state/actions 的 mean/std/q01/q99 各 18 项。若归一化文件路径不存在，可去掉 `--norm-stats` 重跑，记录该项 `UNKNOWN`。记录原命令、退出码与错误；不换数据掩盖失败。

`fps=30` 时理想相邻时间差约 `0.0333 s`。脚本的偏差计数只用于筛查；它不证明视频和机器人状态在物理时钟上完全同步。脚本也不解码图像、不验证训练采样器，因此不能据此宣称训练端 RGB 或无动作填充。

### D. 补上算法语义与人工核对

**目的**：防止仅凭 `(N,18)` 形状就误解动作。对照该数据集的导出脚本、任务配置或采集说明，在记录中写明证据文件；缺证据写 `UNKNOWN`。

- 18 维顺序是否为左臂 7、左夹爪 1、右臂 7、右夹爪 1、头部 2；state 是反馈还是命令，action 是绝对目标还是增量。
- 关节/头部是否为 rad；夹爪在数据集中是否为模型空间 0–1。SDK 的夹爪 0–100 不能直接当作数据集单位。
- `task_index` 对应的任务文本，以及 episode 所属 train / validation / test。若使用合并 v3 数据，注意 `_annotations/windows_h50.csv` 的窗口筛选不会由普通 LeRobot 读取器自动应用。
- 相机键名与左右腕映射；视频/嵌入图像的训练解码是否 RGB、图像帧与数值帧如何对齐。没有抽帧或源码证据就标 `UNKNOWN`，不上传图像。
- `meta/stats.json` 与 OpenPI checkpoint 的 `norm_stats.json` 用途不同；目标权重究竟由哪个数据版本训练，若无训练配置或导出记录就标 `UNKNOWN`。

### E. 填写记录并回传

**目的**：让我在本机能核对 Day 4 是否真的完成。新建 `docs/logs/server/w01_d04_<YYYYMMDD-HHMM>.md`，填写本轮实际结果：运行时间/时区、主机代号、Git commit、脚本 SHA、Python/NumPy/PyArrow 版本、数据集代号与 `info.json` SHA、episode 编号、命令/退出码、完整 JSON 摘要、上述语义证据、`PASS/FAIL/BLOCKED` 和剩余 `UNKNOWN`。若选中片段不足 50 帧，保留该记录，再选一条合格片段。

**PASS 条件**：真实 episode 已读取；版本、三路相机字段、FPS/时间戳、18 维 state/action 的形状/有限值/顺序/单位、归一化身份及不跨段的 50 帧边界均有证据。视觉内容或权重训练数据版本无证据时可以单列 `UNKNOWN`，但不能声称已验证。

只将脱敏记录同步到个人仓库：

```bash
git add docs/logs/server/w01_d04_YYYYMMDD-HHMM.md
git diff --cached --name-status
git diff --cached --check
git commit -m 'docs: record Day 4 server episode audit'
git push origin main
```

把占位文件名替换为实际文件名。不要 `git add .`，不要上传 Parquet、MP4、图像、原始动作、机器人地址、凭据或完整 checkpoint。完成后把**记录文件路径和提交号**发回来，我会核对证据并更新 `PROGRESS.md`。
