# RECAP 复现项目：GPU 服务器信息交付文档

原始交付文件：[DOCX](information_2026-12-04.docx)。本报告引用的服务日志已归档至 [2026-12-04 证据](../../evidence/server/2026-12-04/tron2-policy.log)。

- 文档性质：信息类交付文档，填写 `docs/server/handoff.md` 第 3 节“一次性收齐的资料”清单
- 版本：v2.0（2026-12-04）
- 生成时间：2026-12-04 23:55（Asia/Shanghai）
- 时间口径：本文所有时间均为 Asia/Shanghai（UTC+8）
- 采集方式：本机只读命令、systemd 用户日志（`journalctl --user -u tron2-policy`）、本地 Git 仓库、权重与样本文件哈希
- 脱敏声明：不含服务器地址、登录账号、令牌、机器人/Bridge 地址、原始图像帧与权重文件本体
- 证据边界：文中“已验证”指 2026-12-04 23:40 前后可从本机复核。采集沙箱隔离了 `/dev`，`nvidia-smi` 无法在沙箱内运行；GPU 可用性以服务日志中的 `JAX_GPU_PASS` 与显存空闲值为准，不把沙箱结果当作 GPU 故障

---

## 0. 与交接清单的对应关系

| 交接清单要求 | 本文位置 | 状态 | 说明 |
| --- | --- | --- | --- |
| 源码身份 | §3 | 部分完成 | 部署目录非 Git 仓库；关键文件可对到 VLA 提交，但实际入口脚本未入库 |
| 运行环境 | §2 | 完成 | 版本、驱动、启动单元、监听状态均已记录 |
| 目标权重 | §4 | 部分完成 | 路径、格式、大小、分片结构已记录；平台导出记录与训练配置未绑定 |
| 归一化 | §5 | 完成 | 两份文件哈希相同，入口实际读取 `training_dataset` |
| 输入契约 | §6 | 部分完成 | 维度、相机、布局已确认；颜色顺序与训练 prompt 需现场核对 |
| 输出契约 | §7 | 完成 | 维度、语义、索引、RTC 参数已确认 |
| 离线验收 | §8 | 完成（目标权重） | 2026-12-04 19:48 的 `JAX_GPU_PASS` 与 19:50 的真机试跑可核对 |
| 数据样例 | §6.4 | 部分完成 | 有录制样本的哈希与字段；无脱敏 episode 字段表 |

---

## 1. 结论摘要

1. **目标权重 `lychee_v4_mix_20000` 已在服务器侧完成加载与离线自检。** 2026-12-04 19:48:02 服务日志记录 `loading .../checkpoint/lychee_v4_mix_20000`，19:48:21 输出 `JAX_GPU_PASS`，`actions [50, 18]`、`finite true`、`robot_commands_sent 0`，暖态 RTC 0.33 s。
2. **目标权重还完成了一次 60 s 真机 RTC 试跑。** 19:50:25 启动的客户端会话与同一服务进程对应，产生 1838 条动作执行记录（`runs/20261204-195025-lychee_v4_mix_20000-h25/`）。这是“策略服务 → 机器人客户端”的端到端记录。
3. **交接清单中“目标权重尚无推理记录”的判断已过时。** 该判断对应 2026-12-04 白天及更早的状态；当晚 17:02–21:07 又完成了 10000、25000、20000、29999、15000 五个权重的自检与多轮试跑。
4. **仍不能声称“复现有效”或“具备采摘能力”。** 缺少训练配置绑定、权重来源清单、prompt 一致性证据、真机成功率与失败分类。
5. 当前状态：systemd 单元仍指向 `lychee_v4_mix_15000`，服务在 `127.0.0.1:8003` 监听（20:49:55 加载完成），截至本文生成时仍在运行。

---

## 2. 主机与运行环境

| 项目 | 值 | 来源与边界 |
| --- | --- | --- |
| 主机名 / 系统 | `ubuntu`；Ubuntu 22.04.5 LTS；内核 `7.1.5-custom` | `hostname`、`/etc/os-release`、`uname -a` |
| CPU | AMD EPYC 7402 24 核 48 线程，单路，1 个 NUMA 节点 | `lscpu` |
| 内存 | 125 GiB（检查时约 10 GiB 已用） | `free -h` |
| 磁盘 | 根文件系统 2.0 TiB，已用 656 GiB，可用 1.3 TiB | `df -h` 单次快照，用户配额未知 |
| GPU | NVIDIA RTX A4000，16376 MiB；驱动 `610.57.04` | `lspci` 与 `/proc/driver/nvidia/gpus`；服务日志 19:48 显示空闲 15959 MiB |
| CUDA | 驱动侧 UMD 13.3；系统无 `nvcc`（不需要） | 用户 2026-12-04 会话记录，沙箱内未能复核；推理使用 PyPI CUDA 12 wheel |
| 采集沙箱 | 本机 DSH 沙箱以只读方式挂载根目录并重建 `/dev`，看不到 `/dev/nvidia*` | 因此沙箱内 `nvidia-smi` 失败；GPU 是否可用以服务日志为准 |
| Python | 3.11.18（uv 管理的 CPython 3.11） | `.venv-jax/pyvenv.cfg`、`python -V` |
| 虚拟环境 | `/home/lizhi/tron2_a4000_jax/.venv-jax` | 与系统 Python 隔离，`PYTHONNOUSERSITE=1` |

### 2.1 关键 Python 依赖

| 包 | 版本 |
| --- | --- |
| jax / jaxlib | 0.5.3 / 0.5.3 |
| flax | 0.10.2 |
| optax | 0.2.4 |
| orbax-checkpoint | 0.11.13 |
| numpy | 1.26.4 |
| jax-cuda12-plugin / pjrt | 0.5.3 / 0.5.3 |

依赖锁定文件：`scripts/jax_inference/requirements-linux-cu12.txt`（SHA-256 `f81d1f09f59a65e26ee206f253726a06ecab6ae93db09cd93813ea27a70d6d48`）。

### 2.2 服务形态（实际运行方式）

策略服务由 **systemd 用户单元**托管，不是手工 `nohup`：

```ini
# /home/lizhi/.config/systemd/user/tron2-policy.service
[Service]
WorkingDirectory=/home/lizhi/tron2_a4000_jax
ExecStart=/usr/bin/bash /home/lizhi/Tron2_DSH/start_server.sh checkpoint/lychee_v4_mix_15000 8003
Restart=on-failure
KillSignal=SIGINT
```

| 项目 | 值 |
| --- | --- |
| 单元文件 SHA-256 | `ffa27bdc51e2a6c017bc5a0da37177bf5948c5eb8193a1871b0f8115fa5fa5b8` |
| 启动脚本 | `~/Tron2_DSH/start_server.sh`（`fbcdf7e3…7fd3da`） |
| 换权重脚本 | `~/Tron2_DSH/switch_ckpt.sh`（`28e68e02…dcc6c6`） |
| 权重体检脚本 | `~/Tron2_DSH/check_ckpt.py`（`48103319…db11992e`） |
| 监听地址 | `127.0.0.1:8003`（回环，未对公网开放） |
| 单卡约束 | 一张 A4000 只容纳一份权重；换权重必须先停旧服务 |

操作提示：`systemctl --user` 在普通登录终端可用；在受限采集环境中可能报 “Failed to connect to bus”，此时用 `journalctl --user -u tron2-policy` 仍可取证。

---

## 3. 源码身份

### 3.1 三个不同的“源码位置”

| 位置 | 作用 | 版本状态 |
| --- | --- | --- |
| `/home/lizhi/tron2_a4000_jax` | 部署根目录，含权重、样本、`src/openpi`、`.venv-jax` | **不是 Git 仓库**，无 commit SHA |
| `/home/lizhi/wency/VLA` | 本地 VLA 工作树 | Git 仓库，`origin` 为实验室组织仓库，HEAD `42cb96529f87dbc397195395bba9620198cbdb21`（2026-12-01 21:42） |
| `/home/lizhi/Tron2_DSH` | 服务编排与客户端辅助脚本（auto 入口、体检、切权重、预检） | 不是 Git 仓库 |

### 3.2 实际运行入口

服务日志与单元文件显示，2026-12-04 实际执行的是：

```text
/home/lizhi/Tron2_DSH/serve_tron2_jax_auto.py --checkpoint checkpoint/<权重名> --host 127.0.0.1 --port 8003 --prompt ''
```

| 文件 | SHA-256 | 是否在 VLA 仓库 |
| --- | --- | --- |
| `~/Tron2_DSH/serve_tron2_jax_auto.py` | `30535e2bbcaca2bdd1a4b486c2eb8941f8aa79e7f25af041fd9528d884b62d85` | **否**（仅本机存在） |
| `~/tron2_a4000_jax/scripts/serve_tron2_jax.py` | `4e5d2ca5…53ce8c6`（CRLF 存储） | 是，内容与 VLA 提交 `42cb965` 一致（见 3.3） |
| `~/Tron2_DSH/precheck_live.py` | `1b7a1d4e…fcf8a8d59` | 否 |

> 含义：交接清单要求的“本机改动要与服务器运行版本对应”目前**只做到一半**。若只交出 VLA 仓库，接手人拿不到 `serve_tron2_jax_auto.py`，也无法复现“换权重只改一个参数”的服务行为。

### 3.3 与 VLA 仓库的逐文件比对

对 `src/openpi` 下 68 个受版本控制的文件逐一比较（部署文件按 LF 归一化后计算 Git blob）：

| 结果 | 数量 | 说明 |
| --- | --- | --- |
| 完全一致 | 44 | 推理主链路可对到提交 `42cb965` |
| 部署中缺失 | 23 | 均为测试文件、`py.typed` 与 PyTorch 训练/转换代码，不影响 JAX 推理 |
| 内容不同 | 1 | `src/openpi/training/tron2_task_config.py`（训练配置，未参与推理） |

`scripts/serve_tron2_jax.py` 部署副本为 CRLF 行尾，LF 归一化后 SHA-256 为 `7aea96f7d1874635c4638fa8404952cfdc4795d11299c8bda51da9e23db94ce7`，与 `42cb965` 中的同名文件完全相同。

### 3.4 版本参照

- 旧交接清单记录的本地提交 `605214d4b57ccf6b59d0a971d611ba821b85a3c4`（2026-11-21）是历史提交，已不是当前 HEAD。
- 当前工作树有未提交改动：`.gitignore`、`README_CN.md` 修改，`annotation_platform/` 未跟踪。交接前应提交或明确排除。

---

## 4. 目标权重 `lychee_v4_mix_20000`

| 项目 | 值 |
| --- | --- |
| 路径 | `/home/lizhi/tron2_a4000_jax/checkpoint/lychee_v4_mix_20000/` |
| 体积 | 12,440,841,544 字节（12.4 GB），49 个文件 |
| 格式 | Orbax Checkpoint（OCDBT 存储） |
| 结构 | `_CHECKPOINT_METADATA`、`params/manifest.ocdbt`、`params/ocdbt.process_0/d/`（大分片）、`params/array_metadatas/`、`params/_sharding`、`assets/{training_dataset,input}/norm_stats.json` |
| 参数叶子 | 51 个数组；最大张量 `PaliGemma.llm.layers.mlp.gating_einsum` 形状 `[18, 2, 2048, 4096]` |
| 分片元数据 | `_sharding` 记录 4 设备 FSDP NamedSharding（mesh 为 `[[0,1,2,3]]`），即权重在 4 卡环境保存 |
| 单卡加载 | 已通过：以 `bfloat16` + `SingleDeviceSharding` 在单张 A4000 恢复并完成前向，见 §8 |
| 元数据时间 | `init_timestamp` 2026-12-04 12:01:20，`commit_timestamp` 2026-12-04 12:01:41（+08） |
| 步骤含义 | 目录名中的 `20000` 对应训练步数，但 checkpoint 元数据没有独立 step 字段，**步数只能由目录名与导出记录确认** |
| 来源 | 平台导出后解压到 `checkpoint/`；**未保留该权重的 tar 包名与 SHA-256**（对比：1999 权重有 `tron2_a4000_jax_1999.tar` 与 `ac16b79…bd6843`） |

关键文件指纹：

| 文件 | SHA-256 |
| --- | --- |
| `_CHECKPOINT_METADATA` | `5d67fe0b4e4eefa023803b8bd2939c70cbbe15c1a548d4ea7f0478777232d945` |
| `params/manifest.ocdbt` | `0bc03fa1d8440d252b33f643197b6ee627a878ff85341ee2fb672f8d9dd7e606` |
| `params/_sharding` | `1e9d1ab166a3644c567742d374d6ff2bf61bfa33ec505c36e24a3b34ebf700f3` |

---

## 5. 归一化

目标权重的两份统计文件**内容完全相同**：

| 文件 | SHA-256 | 大小 | 状态 |
| --- | --- | --- | --- |
| `checkpoint/lychee_v4_mix_20000/assets/training_dataset/norm_stats.json` | `7d4223a3399b62e7ecb1d93d2e468958514a5077523e9d029354a301481efe61` | 4356 B | **实际被加载** |
| `checkpoint/lychee_v4_mix_20000/assets/input/norm_stats.json` | `7d4223a3399b62e7ecb1d93d2e468958514a5077523e9d029354a301481efe61` | 4356 B | 未被当前入口使用 |

字段与维度（两份一致）：

| 字段 | 形状 | 说明 |
| --- | --- | --- |
| `norm_stats.state.mean / std / q01 / q99` | `(18,)` float64 | 状态 18 维分位数统计 |
| `norm_stats.actions.mean / std / q01 / q99` | `(18,)` float64 | 动作 18 维分位数统计 |

实际读取的证据（2026-12-04 19:48:02 服务日志）：

```text
NORM_STATS /home/lizhi/tron2_a4000_jax/checkpoint/lychee_v4_mix_20000/assets/training_dataset/norm_stats.json
```

规则：`serve_tron2_jax_auto.py` 先找 `assets/training_dataset`，不存在时才回退到 `assets/input`；`scripts/serve_tron2_jax.py` 固定读取 `assets/training_dataset`。两份文件内容相同，因此当前不会产生数值差异；但**换权重时必须两份一起换或明确只保留一份**，否则回退顺序会在未来造成静默差异。

对照：`checkpoint/1999/assets/training_dataset/norm_stats.json` 的 SHA-256 为 `76e705373de59381b4bd04456af8d4a9251a7edffbef6c5a2e557fbd5254d8e0`，与旧推理手册记录一致。

---

## 6. 输入契约

### 6.1 观测

| 项目 | 值 |
| --- | --- |
| 相机键（客户端 → 服务端） | `cam_high`、`cam_left_wrist`、`cam_right_wrist` |
| 服务端内部映射 | `cam_high → base_0_rgb`、`cam_left_wrist → left_wrist_0_rgb`、`cam_right_wrist → right_wrist_0_rgb` |
| 图像格式 | HWC `uint8`（客户端转置为 CHW）；服务端 `ResizeImages(224, 224)` |
| 分辨率 | 录制样本即 224×224×3，缩放为恒等变换 |
| 颜色顺序 | **代码未做 RGB/BGR 转换，也未断言**；沿用 Bridge 输出的颜色通道。现场需用已知颜色画面确认 |
| state | `(18,)` float32，有限值 |
| state 布局 | `[left_arm(7), left_gripper(1), right_arm(7), right_gripper(1), head(2)]` |
| 单位 | 关节为弧度、夹爪为归一化 0–1、头部 pitch/yaw 为弧度（依据 `docs/norm_stats.md` 与客户端 ServoJ 语义；TRON2 代码未显式校验） |
| 时间戳 | Bridge 每路图像与关节/夹爪带毫秒时间戳，客户端按 `state_max_age: 0.5 s` 检查 |

### 6.2 文本 prompt（存在四种取值，必须对齐训练配置）

| 出现位置 | 值 | 说明 |
| --- | --- | --- |
| 服务启动参数（systemd） | `--prompt ''`（空） | 12-04 所有服务的默认值；请求未带 prompt 时使用 |
| 旧客户端模板 / 项目指南 | `lichi-4321` | 1999 及旧部署示例 |
| 12-04 真机试跑客户端 | `Pick a lychee and place it into the basket.` | `runs/20261204-195025-…/client.yaml` 与 `precheck.json` |
| 录制样本内嵌 | `Pick the lychee cluster with the left hand and carry it to the blue bin.` | `assets/recorded_obs.npz` 的 `prompt` 字段 |

风险：若训练用的 prompt 是 `lichi-4321`，12-04 试跑却发送了英文长句，模型的指令条件与训练分布不一致，结果不能直接用于评估权重质量。**交接前必须从平台训练参数中取回真实 prompt，并只保留一个值。**

### 6.3 分词器与样本

| 文件 | 大小 | SHA-256 |
| --- | --- | --- |
| `assets/paligemma_tokenizer.model` | 4,264,023 B | `8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6` |
| `assets/recorded_obs.npz` | 283,518 B | `605db5d5cd963ec912410e9246deb3df3cef98048e18b843704ea5c664d3ce79` |

样本内容（`allow_pickle=False`）：

| 键 | 形状 / 值 | 说明 |
| --- | --- | --- |
| `state` | `(18,)` float32 | 与输入布局一致，有限值 |
| `actions` | `(50, 18)` float32 | 同段录制的动作 |
| `cam_high` / `cam_left_wrist` / `cam_right_wrist` | `(224, 224, 3)` uint8 | 三路图像 |
| `episode` / `start_frame` / `task_index` | 94 / 180 / 2 | 数据溯源信息 |
| `prompt` | 72 字符 | 见 §6.2 |

### 6.4 数据样例

当前只有一条录制观测样本，没有脱敏的 LeRobot episode 字段表、帧率与缺帧统计。交接清单中的“数据样例”只完成到样本哈希与字段级。

---

## 7. 输出契约

| 项目 | 值 |
| --- | --- |
| `actions` | `(50, 18)`，反归一化后的**绝对目标**（非关节增量），float64 |
| `raw_actions` | `(50, 32)`，模型空间原始前缀（32 维模型动作，前 18 维为物理动作） |
| 动作块长度 | `action_horizon = 50` |
| 控制频率 | 客户端 `fps: 30`；后台 ServoJ 发布频率 `publish_rate: 300` |
| 单次推理耗时 | 暖态 RTC 0.33 s（见 §8）；首次含编译 4–5 s |
| RTC 参数 | `inference_delay=20` 帧、`prev_chunk_left_over_len=40`、`prefix_horizon=40`、`max_guidance_weight=10.0` |
| 12-04 试跑参数 | `execution_horizon=25`、`delay=10`、`trained_rtc_mode=true`、`duration=60 s` |
| 服务元数据 | `backend=jax`、`rtc_enabled=true`、`state_dim=18`、`action_dim=18`、`action_horizon=50` |

18 维物理动作索引：

| 索引 | 含义 |
| --- | --- |
| 0–6 | 左臂 7 关节 |
| 7 | 左夹爪 |
| 8–14 | 右臂 7 关节 |
| 15 | 右夹爪 |
| 16–17 | 头部 pitch / yaw |

语义注意：维度相同不代表可用，关节顺序、单位、绝对/增量与归一化必须同时匹配。`raw_actions` 只用于 RTC 引导，不得下发硬件；RTC 前缀应取 `raw_actions[10:]` 补齐到 50 帧，而不是反归一化后的 `(50, 18)`。

---

## 8. 验收记录

### 8.1 时间线（2026-12-04 及历史）

| 时间（+08） | 权重 | 事件 | 证据 |
| --- | --- | --- | --- |
| 2026-11-21 | `checkpoint/1999` | `JAX_GPU_PASS`，`standard_first_s=18.938`、`rtc_first_s=20.202`、`rtc_warm_s=0.327` | `docs/tron2_a4000_jax.md` §3 |
| 2026-11-21 00:30 | `checkpoint/1999` | WebSocket 回放 `LINUX_WS_PASS`，`standard/rtc` 均 `(50,18)` 有限值 | `results/20261121-003054-076648/actions.npz`（`1ae60c0d…43137ac`） |
| 2026-12-04 17:02 / 17:03 | `lychee_v4_mix_10000` | 两次加载自检通过 | journal（PID 639904 / 640266） |
| 2026-12-04 19:07 | `lychee_v4_mix_25000` | 加载自检通过（4.154 / 4.512 / 0.326 s） | journal（PID 646413） |
| **2026-12-04 19:48** | **`lychee_v4_mix_20000`** | **加载 + 自检通过（4.24 / 4.525 / 0.33 s）** | journal（PID 652856） |
| 2026-12-04 19:49:57 | `lychee_v4_mix_20000` | 客户端预检：读一帧真实现场观测，请求一段动作，未执行 | `runs/pre_lychee_v4_mix_20000/precheck.json` |
| 2026-12-04 19:50:25–19:51:26 | `lychee_v4_mix_20000` | 60 s RTC 真机试跑，1838 条动作执行记录 | `runs/20261204-195025-lychee_v4_mix_20000-h25/` |
| 2026-12-04 20:13 / 20:14 | `lychee_v4_mix_29999` | 加载自检通过（4.083 / 4.508 / 0.327 s） | journal（PID 657519） |
| 2026-12-04 20:49 | `lychee_v4_mix_15000` | 加载自检通过（4.17 / 4.43 / 0.326 s） | journal（PID 662561） |
| 2026-12-04 20:51–21:07 | `lychee_v4_mix_15000` | 多轮试跑（连接记录 10 次） | journal（connection open） |

### 8.2 目标权重的原始自检输出

```text
12月 04 19:48:01 [serve] checkpoint/lychee_v4_mix_20000 on 127.0.0.1:8003 (free 15959 MiB)
12月 04 19:48:02 JAX 0.5.3: NVIDIA RTX A4000; loading /home/lizhi/tron2_a4000_jax/checkpoint/lychee_v4_mix_20000
12月 04 19:48:02 DIMS state_dim=18 action_dim=18 (norm_stats 18/18)
12月 04 19:48:02 NORM_STATS /home/lizhi/tron2_a4000_jax/checkpoint/lychee_v4_mix_20000/assets/training_dataset/norm_stats.json
12月 04 19:48:02 OBSERVATION sample:assets/recorded_obs.npz
12月 04 19:48:21 JAX_GPU_PASS {"gpu": "NVIDIA RTX A4000", "prompt": "", "actions": [50, 18], "finite": true, "standard_first_s": 4.24, "rtc_first_s": 4.525, "rtc_warm_s": 0.33, "robot_commands_sent": 0}
12月 04 19:48:21 Listening on 127.0.0.1:8003
```

### 8.3 真机试跑记录（20000）

| 项目 | 值 |
| --- | --- |
| 目录 | `runs/20261204-195025-lychee_v4_mix_20000-h25/` |
| 客户端参数 | `duration=60`、`fps=30`、`execution_horizon=25`、`delay=10`、`rtc_enabled=true`、`trained_rtc_mode=true`、`state_max_age=0.5` |
| prompt | `Pick a lychee and place it into the basket.` |
| 动作记录 | `rtc_action_data.csv` 1839 行（含表头，1838 条 ≈ 61 s @30 fps） |
| 状态记录 | `rtc_state_data.csv` 74 行（含表头） |
| 夹爪监视 | `grasp/left_20261204T115040_775418Z.csv`（UTC 11:50:40 对应本地 19:50:40） |
| 预检相机龄 | `[-2, -21, 0] ms`（存在小幅时钟偏差，上限检查通过） |

**证明范围**：该权重能被服务加载、能对真实现场观测产生 50×18 动作并下发执行。
**不能证明**：抓取成功率、失败类型、不同 prompt 的敏感性、长期稳定性；目录中没有人工标注的成功/失败字段。

### 8.4 验收口径对照

| 口径 | 状态 | 依据 |
| --- | --- | --- |
| 环境可用 | 已验证 | 驱动、GPU 识别、JAX GPU 后端、显存余量 |
| 目标模型可推理 | 已验证（20000） | 19:48 `JAX_GPU_PASS`，含归一化路径 |
| 服务接口可回放 | 部分验证 | 20000 做过预检与真机试跑；**录制样本的 WebSocket 回放专项只在 1999 上做过** |
| 改动可重现 | 未完成 | 实际入口未入库、训练配置未绑定、权重 tar 未留存 |
| 真机采摘能力 | 未评估 | 无成功率与失败样本记录 |

---

## 9. 交接摘要（填写版）

```text
检查日期：2026-12-04
实际执行的源码目录：/home/lizhi/tron2_a4000_jax（部署）+ /home/lizhi/Tron2_DSH（服务编排与实际入口）
源码 commit 或快照 SHA-256：VLA@42cb96529f87dbc397195395bba9620198cbdb21（src/openpi 44/68 一致）；
  serve_tron2_jax.py 7aea96f7…db94ce7（LF）/ 4e5d2ca5…53ce8c6（CRLF）；
  serve_tron2_jax_auto.py 30535e2b…84b62d85（未入库）
虚拟环境 Python / JAX / jaxlib：3.11.18 / 0.5.3 / 0.5.3
目标 checkpoint：lychee_v4_mix_20000
目标权重来源及对应训练配置：平台导出（tar 与 SHA-256 未留存）；训练配置、prompt、数据版本未绑定（待补）
使用的归一化目录（input 或 training_dataset）：assets/training_dataset
两份 norm_stats.json 的 SHA-256：7d4223a3399b62e7ecb1d93d2e468958514a5077523e9d029354a301481efe61（两份完全相同）
三路相机名称、图像形状/颜色顺序：cam_high / cam_left_wrist / cam_right_wrist；224×224×3 uint8 HWC→CHW；颜色顺序未断言（待现场确认）
state 字段、维度、关节顺序和单位：18 维 = left_arm 7 + left_gripper 1 + right_arm 7 + right_gripper 1 + head 2；关节/头部弧度，夹爪归一化 0–1
action 字段、维度、绝对/增量语义和单位：50×18 绝对值（非增量），同布局；关节/头部弧度，夹爪归一化 0–1
动作块长度与控制频率：H=50；客户端 fps=30；ServoJ publish_rate=300；12-04 试跑 execution_horizon=25
推理入口、参数和实际加载路径：systemd tron2-policy → start_server.sh checkpoint/lychee_v4_mix_20000 8003
  → serve_tron2_jax_auto.py --checkpoint checkpoint/lychee_v4_mix_20000 --host 127.0.0.1 --port 8003 --prompt ''
离线自检输出形状、finite、耗时、峰值显存：actions [50,18]、finite true、4.24 / 4.525 / 0.33 s、空闲 15959 MiB（峰值未记录）
录制样本回放结果与日志位置：1999：results/20261121-003054-076648/actions.npz（1ae60c0d…43137ac）；
  20000：runs/20261204-195025-lychee_v4_mix_20000-h25/（真机 60 s，非录制回放）
已知限制、失败样例或未完成项：见 §10
```

---

## 10. 未完成项、风险与建议

| 级别 | 项目 | 影响 | 建议 |
| --- | --- | --- | --- |
| 高 | 训练 prompt 未绑定 | 四种 prompt 并存，无法判断 12-04 试跑是否在训练分布内 | 从平台训练参数取回真实 prompt，写入 profile 与服务默认值，只保留一个 |
| 高 | 实际入口未入库 | 接手人只有 VLA 仓库时无法复现 auto 服务 | 将 `serve_tron2_jax_auto.py`、`check_ckpt.py`、`start_server.sh`、`switch_ckpt.sh` 提交到仓库并打 tag |
| 中 | 权重来源未留存 | 无法证明 `lychee_v4_mix_20000` 与平台训练产物的对应关系 | 补记 tar 包名、SHA-256、导出时间与训练任务 ID |
| 中 | 训练配置与数据版本缺失 | 不能判断 18 维布局、归一化、prompt 是否与训练一致 | 导出训练 YAML/配置摘要与数据版本号，随权重一起归档 |
| 中 | 颜色顺序未断言 | 图像通道错误会显著降低效果，且不易察觉 | 用已知颜色画面做一次对比，确认 RGB/BGR 后在文档中固定 |
| 中 | 真机成功率无记录 | 不能据此宣称采摘能力 | 每轮试跑补“尝试/成功/失败类型”三列，或使用已有 grasp 日志人工标注 |
| 低 | 两份 norm_stats 内容相同 | 当前无歧义，但回退逻辑未来可能静默生效 | 约定只保留 `training_dataset` 一份，或校验两份哈希一致后再启动 |
| 低 | 日志只存在 journal | systemd journal 会轮转，证据可能丢失 | 每次验收后导出：`journalctl --user -u tron2-policy --since ... > 归档` |
| 低 | 4 卡分片权重在单卡恢复 | 已通过，但重存权重时设备网格会变化 | 保留 `_sharding`，换卡数重存后重新做 `JAX_GPU_PASS` |
| 低 | 相机时间戳出现负龄 | 说明 Bridge 与本机存在 2–21 ms 时钟偏差 | 校时（chrony/NTP），保持 `state_max_age=0.5 s` 不放宽 |

---

## 11. 复现与核对命令

### 11.1 权重体检（不占 GPU）

```bash
python3 ~/Tron2_DSH/check_ckpt.py ~/tron2_a4000_jax/checkpoint/lychee_v4_mix_20000
# 期望：FILES 49  SIZE 12.4 GB  DIMS state=18 actions=18  RESULT OK
```

### 11.2 离线自检

```bash
cd ~/tron2_a4000_jax
bash scripts/jax_inference/run.sh check --checkpoint checkpoint/lychee_v4_mix_20000
# 或使用当前服务入口：
.venv-jax/bin/python -u ~/Tron2_DSH/serve_tron2_jax_auto.py \
  --checkpoint checkpoint/lychee_v4_mix_20000 --check-only
```

通过标准：`loading` 路径正确、`NORM_STATS` 指向 `assets/training_dataset`、`JAX_GPU_PASS`、`actions [50,18]`、`finite true`、`robot_commands_sent 0`。

### 11.3 启动服务与换权重

```bash
bash ~/Tron2_DSH/switch_ckpt.sh lychee_v4_mix_20000   # 改单元 → 重启 → 等就绪 → 打印实际加载路径
journalctl --user -u tron2-policy -n 20 --no-pager | grep -E "loading |NORM_STATS|DIMS |Listening"
curl -fsS http://127.0.0.1:8003/healthz
```

注意：`/healthz` 返回 OK 只证明端口可达，**不能证明加载的是哪份权重**；必须核对 `loading` 行。

### 11.4 录制样本回放（客户端）

```bash
cd ~/tron2_a4000_jax
PYTHONPATH="$PWD/packages/openpi-client/src" .venv-jax/bin/python - <<'PY'
from datetime import datetime
from pathlib import Path
import numpy as np
from openpi_client.websocket_client_policy import WebsocketClientPolicy

client = WebsocketClientPolicy(host='127.0.0.1', port=8003)
assert all(client.get_server_metadata().get(k) == v for k, v in
           dict(backend='jax', rtc_enabled=True, state_dim=18, action_dim=18, action_horizon=50).items())
with np.load('assets/recorded_obs.npz', allow_pickle=False) as rec:
    obs = {'state': rec['state'],
           'images': {n: rec[n].transpose(2, 0, 1)
                      for n in ('cam_high', 'cam_left_wrist', 'cam_right_wrist')},
           'prompt': str(rec['prompt'])}
first = client.infer(obs, return_raw_actions=True)
raw = np.asarray(first['raw_actions'])
assert raw.shape == (50, 32) and np.isfinite(raw).all()
prefix = np.zeros_like(raw); prefix[:40] = raw[10:]
second = client.infer(obs, prev_chunk_left_over=prefix, prev_chunk_left_over_len=40,
                      prefix_horizon=40, inference_delay=20, max_guidance_weight=10.0)
folder = Path('results') / datetime.now().strftime('%Y%m%d-%H%M%S-%f'); folder.mkdir(parents=True)
np.savez(folder / 'actions.npz', standard=np.asarray(first['actions']),
         rtc=np.asarray(second['actions']), state=obs['state'], prompt=obs['prompt'])
print('LINUX_WS_PASS', (folder / 'actions.npz').resolve())
PY
```

### 11.5 证据归档

```bash
journalctl --user -u tron2-policy --since "2026-12-04 00:00" --no-pager \
  > evidence/server/2026-12-04/tron2-policy.log
# 已归档：319 行，SHA-256 29b2cd648a24d4d18131888a72fd130223d18ea8d5a9075b8528413a44e14bae
```

---

## 12. 脱敏与使用边界

- 本文不含服务器 IP、登录账号、令牌、机器人控制器与 Bridge 地址、原始图像帧、权重二进制。
- 机器人地址、Bridge 地址、`.local.yaml` 与原始数据留在获准的存储位置，不随仓库分发。
- 源码公开不等于功能安全批准；真机控制与采摘效果属于独立验收，离线推理通过不代表策略可稳定采摘。
- 现阶段目标是**基于 π₀.₅ 的 RECAP 方法复现**，不应标注为官方 π*₀.₆ 权重或实现。

---

## 附录 A：关键文件哈希清单

| 文件 | SHA-256 | 备注 |
| --- | --- | --- |
| `serve_tron2_jax_auto.py` | `30535e2bbcaca2bdd1a4b486c2eb8941f8aa79e7f25af041fd9528d884b62d85` | 实际入口，未入库 |
| `scripts/serve_tron2_jax.py`（部署，CRLF） | `4e5d2ca52b111df9efef108d5bf54f9292c431107e50f64e112815ca553ce8c6` | 仓库同名文件为 LF |
| `scripts/serve_tron2_jax.py`（LF 归一化） | `7aea96f7d1874635c4638fa8404952cfdc4795d11299c8bda51da9e23db94ce7` | 与 VLA@42cb965 一致 |
| `src/openpi/policies/tron2_policy.py` | `0db069d3e3cb100ac926c20a75ac269691a85b35fc7176f874b12fae21dbc0fc` | 与仓库一致 |
| `src/openpi/shared/normalize.py` | `803fb77c829934939ab521c9746b5ad2666e2291979518af05d5e2286ed92267` | |
| `src/openpi/models/pi0_config.py` | `1aeeebf6f86c5fcf5390df5d588d30c84560c06baae581220cd51f6e8808bc24` | |
| `scripts/jax_inference/run.sh` | `f81d1f09f59a65e26ee206f253726a06ecab6ae93db09cd93813ea27a70d6d48` | |
| `~/Tron2_DSH/check_ckpt.py` | `481033190f4de429a124c771d0d2851d160862e5864be868a0932bc7db11992e` | |
| `~/Tron2_DSH/start_server.sh` | `fbcdf7e374baa215e5519935e779a074cfddd1f03a75a95541ea7b64397fd3da` | |
| `~/Tron2_DSH/switch_ckpt.sh` | `28e68e028ac5a4a4b1b9f451edb0c7eeb50ac87bf26935400fe3eaf587dcc6c6` | |
| `~/Tron2_DSH/precheck_live.py` | `1b7a1d4e11ffb2eb653aedd33022d1a78c818f660964485ae057d57fcf8a8d59` | |
| `tron2-policy.service` | `ffa27bdc51e2a6c017bc5a0da37177bf5948c5eb8193a1871b0f8115fa5fa5b8` | 当前 ExecStart 指向 15000 |
| `assets/paligemma_tokenizer.model` | `8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6` | 4,264,023 B |
| `assets/recorded_obs.npz` | `605db5d5cd963ec912410e9246deb3df3cef98048e18b843704ea5c664d3ce79` | 283,518 B |
| `checkpoint/lychee_v4_mix_20000/assets/training_dataset/norm_stats.json` | `7d4223a3399b62e7ecb1d93d2e468958514a5077523e9d029354a301481efe61` | 4,356 B |
| `checkpoint/lychee_v4_mix_20000/assets/input/norm_stats.json` | `7d4223a3399b62e7ecb1d93d2e468958514a5077523e9d029354a301481efe61` | 与上者相同 |
| `checkpoint/lychee_v4_mix_20000/_CHECKPOINT_METADATA` | `5d67fe0b4e4eefa023803b8bd2939c70cbbe15c1a548d4ea7f0478777232d945` | |
| `checkpoint/lychee_v4_mix_20000/params/manifest.ocdbt` | `0bc03fa1d8440d252b33f643197b6ee627a878ff85341ee2fb672f8d9dd7e606` | |
| `checkpoint/lychee_v4_mix_20000/params/_sharding` | `1e9d1ab166a3644c567742d374d6ff2bf61bfa33ec505c36e24a3b34ebf700f3` | |
| `checkpoint/1999/assets/training_dataset/norm_stats.json` | `76e705373de59381b4bd04456af8d4a9251a7edffbef6c5a2e557fbd5254d8e0` | 旧手册同值 |
| `results/20261121-003054-076648/actions.npz` | `1ae60c0d74b0d8aeeab789fa844e5d8ce244c999199ed0ec7d823c81de1437ac` | 1999 WS 回放 |

## 附录 B：证据路径索引

| 证据 | 路径 |
| --- | --- |
| 服务加载/自检日志 | `journalctl --user -u tron2-policy`（2026-12-04 17:02–21:06）；已归档 `evidence/server/2026-12-04/tron2-policy.log`（`29b2cd64…14bae`） |
| 服务单元 | `~/.config/systemd/user/tron2-policy.service` |
| 目标权重 | `~/tron2_a4000_jax/checkpoint/lychee_v4_mix_20000/` |
| 归一化 | `~/tron2_a4000_jax/checkpoint/lychee_v4_mix_20000/assets/{training_dataset,input}/norm_stats.json` |
| 录制样本 | `~/tron2_a4000_jax/assets/recorded_obs.npz` |
| 1999 WS 回放 | `~/tron2_a4000_jax/results/20261121-*/actions.npz` |
| 20000 预检 | `~/Tron2_DSH/runs/pre_lychee_v4_mix_20000/` |
| 20000 真机试跑 | `~/Tron2_DSH/runs/20261204-195025-lychee_v4_mix_20000-h25/` |
| 本地 VLA 仓库 | `~/wency/VLA`（HEAD `42cb965`，工作树有未提交改动） |
