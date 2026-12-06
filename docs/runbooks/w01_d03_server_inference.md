# W01-D03：`lychee_v4_mix_20000` 服务器离线推理验收单

状态：**已完成（2026-12-05 21:56，PASS）**。编写于 2026-12-05；本单用于取得可追溯的 Day 3 证据，不把旧日志写成本轮结果。本轮运行记录见 [w01_d03_lychee_v4_mix_20000_20261205-2156.md](../logs/server/w01_d03_lychee_v4_mix_20000_20261205-2156.md)。

## 为什么在服务器跑

完整 Orbax checkpoint 位于服务器 `~/tron2_a4000_jax/checkpoint/lychee_v4_mix_20000/`，约 12.4 GB。个人 GitHub 仓库里的 `evidence/checkpoint-manifests/lychee_v4_mix_20000/` 只是身份清单，缺少 40 个参数数据分片，不能加载模型。本轮只做**录制样本的离线推理**；不启动训练、不连接或控制机器人、不使用 `switch_ckpt.sh` 切换当前服务。

已有证据与边界见 `../server/information_2026-12-04.md` §8；本单第 3 节列出必须核对的输入输出字段。服务器实际运行入口 `~/Tron2_DSH/serve_tron2_jax_auto.py` 未纳入个人仓库，故必须记录该文件 SHA-256；不能用本机 OpenPI commit 代替它。

## 执行前提

1. 在已获准的服务器终端操作；`hostname` 应为交付记录中的 `ubuntu`，工作目录应是 `~/tron2_a4000_jax`。若身份或路径不同，先记录差异，不照搬命令。
2. 只在 GPU 空闲且不会影响正在运行的策略服务时做新的模型加载。单张 RTX A4000 通常放不下并行的两份此类权重；若 `tron2-policy` 正在占用 GPU，请预约空闲时段，不直接停止他人的进程或改 systemd 单元。本轮允许先只完成静态检查，标记 GPU 推理 `BLOCKED`。
3. 只使用服务器已有的 `.venv-jax` 和脚本；不安装依赖、不改系统、不开机器人客户端。`--check-only` 应只加载模型和录制样本、打印结果并退出。若当前脚本的 `--help` 或源码不支持这种行为，停止在预检阶段。

## 1. 只读预检

**目的**：确认服务器身份、目标文件和 GPU 占用，不改变运行环境。

```bash
hostname
cd ~/tron2_a4000_jax
pwd
test -f checkpoint/lychee_v4_mix_20000/_CHECKPOINT_METADATA && echo CHECKPOINT_FOUND
test -f assets/recorded_obs.npz && echo SAMPLE_FOUND
test -f assets/paligemma_tokenizer.model && echo TOKENIZER_FOUND
test -f ~/Tron2_DSH/serve_tron2_jax_auto.py && echo ENTRY_FOUND
nvidia-smi
systemctl --user is-active tron2-policy
```

**预期**：四个 `*_FOUND` 均出现；记录 `nvidia-smi` 的 GPU 型号、已用/可用显存、占用进程和当前服务状态。`is-active` 返回非零时可能只表示服务未运行；保留原始输出。若 GPU 正被服务占用，本轮不启动第二份模型。

**目的**：记录本轮实际使用的代码、样本和归一化文件身份。哈希只读文件；不打印样本图像或统计数值。

```bash
sha256sum ~/Tron2_DSH/serve_tron2_jax_auto.py \
  scripts/serve_tron2_jax.py \
  assets/recorded_obs.npz \
  assets/paligemma_tokenizer.model \
  checkpoint/lychee_v4_mix_20000/assets/training_dataset/norm_stats.json \
  checkpoint/lychee_v4_mix_20000/assets/input/norm_stats.json
.venv-jax/bin/python --version
.venv-jax/bin/python -c 'import importlib.metadata as m; print({n:m.version(n) for n in ("jax","jaxlib","flax","orbax-checkpoint","numpy")})'
.venv-jax/bin/python -u ~/Tron2_DSH/serve_tron2_jax_auto.py --help
rg -n 'check.only|serve_forever|robot|env.reset|WebsocketPolicyServer' ~/Tron2_DSH/serve_tron2_jax_auto.py
```

**预期**：记录每个 SHA-256、Python/关键包版本；两份统计文件应与本仓库清单的 `7d4223a3399b62e7ecb1d93d2e468958514a5077523e9d029354a301481efe61` 一致。`--help` 应显示 `--checkpoint`、`--check-only` 和 `--prompt`；再读相关源码，确认 `--check-only` 在启动 WebSocket/机器人相关路径之前退出。若参数或控制流不符，先记录差异，不运行下一步。交付文档中旧样本和 tokenizer 哈希分别为 `605db5d5…d3ce79`、`8986bb4f…168fc6`，以本轮实测完整哈希为准。

**目的**：核对 checkpoint 基本结构与 18 维统计。下面的体检脚本来自服务器交付记录，仅读取文件；如脚本不存在，保留错误。

```bash
python3 ~/Tron2_DSH/check_ckpt.py ~/tron2_a4000_jax/checkpoint/lychee_v4_mix_20000
```

**预期**：交付记录中的输出为 `FILES 49`、约 `12.4 GB`、`DIMS state=18 actions=18`、`RESULT OK`。这不是对每个文件的 SHA-256 校验；若需完整身份验收，应在 checkpoint 根目录使用本仓库的 `SHA256SUMS` 对 49 项执行 `sha256sum -c`，并记录全部通过数。大文件校验会读取约 12.4 GB 磁盘数据，可另择时间做。

## 2. 离线推理

**目的**：用目标权重和一条录制样本，验证 JAX 能恢复参数并输出有限的动作块。先确认第 1 步看到 GPU 空闲；命令不带 `--host`/`--port`，保留 `--check-only`，不启动策略服务。显式传 `--prompt ''` 是为了复核 2026-12-04 的空默认 prompt；它**不代表**训练时使用的文本。若 `--help` 显示参数不同，先停下核对实际脚本。

```bash
cd ~/tron2_a4000_jax
.venv-jax/bin/python -u ~/Tron2_DSH/serve_tron2_jax_auto.py \
  --checkpoint checkpoint/lychee_v4_mix_20000 \
  --check-only --prompt ''
```

**预期**：日志显示实际 `loading .../lychee_v4_mix_20000`、`DIMS state_dim=18 action_dim=18`、实际 `NORM_STATS` 路径、`OBSERVATION` 样本路径、`JAX_GPU_PASS`；输出 `actions [50,18]`、`finite true`、`robot_commands_sent 0`，然后进程退出。记录标准推理、RTC 首次和 RTC 暖态耗时（若脚本提供）。首次耗时通常包含 JAX 编译，不能直接当控制周期。若任何一项不符，记 `FAIL` 并保留报错，不改用其他权重掩盖失败。

**目的**：留存本轮 GPU 后状态。该快照不是峰值显存；没有专门监测时把峰值标为 `NOT MEASURED`。

```bash
nvidia-smi
```

**预期**：记录推理后显存和占用进程；确认未遗留新的服务进程。本轮不调用 `env.reset()`、机器人 SDK/ROS、`switch_ckpt.sh` 或真机客户端。

## 3. 必填验收记录模板

将以下内容另存为服务器上的单次运行记录，文件名建议 `w01_d03_lychee_v4_mix_20000_<YYYYMMDD-HHMM>.md`。只填实际输出；没有测到的写 `UNKNOWN`、`NOT MEASURED` 或 `BLOCKED`，不要抄旧日志冒充本轮结果。

```text
运行时间与时区：
操作者/主机名（可脱敏）：
结果：PASS / FAIL / BLOCKED
实际命令、退出码：
代码入口绝对路径及 SHA-256：
部署源码版本或快照 SHA-256：
Python / JAX / jaxlib / Flax / Orbax / Numpy：
GPU 型号、运行前空闲/已用显存、已有进程：
checkpoint 绝对路径、体检文件数/大小/维度/结果：
checkpoint 完整 49 项哈希校验：PASS / FAIL / NOT RUN
实际读取的 norm_stats 路径和 SHA-256：
两份 norm_stats 是否相同：
录制样本路径及 SHA-256、tokenizer SHA-256：
三路相机各自 shape/dtype/颜色顺序证据：
state shape/dtype/18 维字段顺序/单位证据：
prompt 的实际值或脱敏摘要、来源；训练 prompt 是否已核对：
输出 actions shape/dtype/有限值、绝对或增量、单位证据：
raw_actions shape/dtype（若入口打印）：
标准首次 / RTC 首次 / RTC 暖态耗时：
GPU 运行后显存、峰值显存（未监测写 NOT MEASURED）：
是否启动服务或发送机器人命令：
关键日志原文：loading / DIMS / NORM_STATS / OBSERVATION / JAX_GPU_PASS 或错误栈
与 2026-12-04 旧记录相比的差异：
待确认项与下一步：
```

`PASS` 需要同时满足：明确加载目标 checkpoint、统计文件与样本可追溯、输出 `(50,18)` 且有限、`robot_commands_sent=0`、命令正常退出。颜色顺序、训练 prompt 和物理单位若缺少来源，可标为独立的 `UNKNOWN`；数值推理通过不等于任务效果或真机安全性通过。

## 4. 同步回个人仓库

把**脱敏的运行记录**放到个人仓库 `docs/logs/server/`，必要的日志摘录放 `evidence/server/<日期>/`，再按 `docs/sync_workflow.md` 同步 GitHub；保留本轮命令、输出与哈希。不要上传完整 checkpoint、录制 `npz`、原始图像、机器人地址、凭据或未脱敏控制日志。同步后在本机更新 `PROGRESS.md`：本轮 `PASS` 才能写“目标权重离线推理复验通过”；若 `BLOCKED`，写清 GPU 占用或入口差异。
