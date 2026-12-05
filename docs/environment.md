# W01-D01 开发环境检查

日期：2026-12-04（Asia/Shanghai）
状态：DONE（2026-12-05 接受基础环境盘点；目标权重兼容性仍 UNKNOWN）
依据：用户提供的 `PROJECT_PLAN.md`，第 4、8、10 节。

## 检查范围和证据来源

Codex 工具运行于本地 VLA 工作目录，不在 GPU 服务器。服务器数据由用户在已登录的 SSH 终端执行只读命令后提供；下表是**用户提供的命令输出**，并非 Codex 直接登录复核。记录已隐去服务器地址、登录名和进程 PID。Codex 的免交互 SSH 尝试未通过认证，因此不把本机结果混作服务器结果。

## 服务器环境快照

| 项目 | 结果 | 命令或证据 | 状态 |
| --- | --- | --- | --- |
| 主机范围 | 独立 GPU 服务器，非本地 ThinkBook | `hostname; whoami; pwd` 与 SSH 会话输出 | 已确认机器不同；身份已脱敏 |
| GPU | 1 × NVIDIA RTX A4000，16376 MiB 显存 | `nvidia-smi` | 已观测 |
| GPU 占用 | 12197 MiB / 16376 MiB；其中一个 JAX 虚拟环境 Python 进程约占 12170 MiB | `nvidia-smi` 的一次快照 | 已观测；占用随时间变化 |
| NVIDIA 驱动侧版本 | 610.57.04；CUDA UMD Version 13.3 | `nvidia-smi` | 已观测；不等于 Toolkit 版本 |
| CUDA Toolkit | 当前 shell 找不到 `nvcc` | `nvcc --version` | UNKNOWN：可能未安装或未加入 PATH |
| 操作系统 | Ubuntu 22.04.5 LTS，内核 `7.1.5-custom` | `lsb_release -a; uname -r` | 已观测 |
| CPU | AMD EPYC 7402，24 核、48 线程 | `lscpu` | 已观测 |
| RAM | 总量 125 GiB，检查时可用 111 GiB；无 swap | `free -h` | 已观测；占用随时间变化 |
| 磁盘 | 用户目录所在文件系统总量约 2.0 TiB，检查时可用约 1.3 TiB | `df -h <server-home>` | 已观测；配额 UNKNOWN |
| 当前 shell 的 Python | `/usr/bin/python3`，3.10.12 | `python3 --version; command -v python3` | 已观测 |
| 当前 shell 的环境工具 | `conda` 不在 PATH；系统 Python 无 `pip` 模块 | `command -v conda; conda env list; python3 -m pip list ...` | 已观测；不代表其他虚拟环境 |
| JAX 虚拟环境 | 候选 `.venv-jax`：JAX 0.5.3、jaxlib 0.5.3、Flax 0.10.2、Optax 0.2.4、Orbax 0.11.13；包元数据检查未找到 Torch、LeRobot、OpenPI 发布包 | 虚拟环境 Python 的 `importlib.metadata` 只读查询 | 已观测；不证明运行进程或厂家平台配置 |
| 实际训练框架 | GPU 进程路径显示 `.venv-jax/bin/python`；尚未核对启动命令及厂家训练平台 | `nvidia-smi` | UNKNOWN |

`nvidia-smi` 中的 CUDA 字样是驱动侧支持信息；要确认安装的 CUDA Toolkit，需检查 `nvcc` 或环境文档。当前只有驱动侧信息。GPU 已有进程占用，此次未启动训练。

## 源码与权重候选

限定在服务器用户主目录、限定深度的 `find` 查找显示：

- 有 `tron2_openpi-main/`、`tron2_a4000_jax/`、`wency/VLA/` 等 OpenPI/VLA 源码候选目录。
- 用户指定 `tron2_a4000_jax/checkpoint/lychee_v4_mix_20000/` 为目标 checkpoint。只读目录检查发现 `_CHECKPOINT_METADATA`、`params/_METADATA`、`params/manifest.ocdbt` 等 Orbax 风格文件，以及 `assets/training_dataset/norm_stats.json` 和 `assets/input/norm_stats.json`。模型配置、两份统计的字段/维度及使用哪份 assets 尚待核对。
- `tron2_a4000_jax/checkpoint/` 下有多个含 `_CHECKPOINT_METADATA` 的目录。此前只读检查的是**另一个候选** `checkpoint/19999/`，它有 `params/manifest.ocdbt`、`params/_METADATA` 和 `assets/training_dataset/norm_stats.json`；这些结果不能代替目标目录的检查。
- 搜索结果还含工具缓存、其他模型和 `.pth` 扩展名文件；不能将这些视为 π₀.₅ 权重。
- `tron2_a4000_jax/` 经 `git rev-parse HEAD` 检查不是 Git 仓库，因此该目录的 commit SHA 无法从当前副本取得。源码来源、权重对应训练配置仍为 `UNKNOWN`。用户确认已获准导出，但实际导出能力尚未测试。

本地工作区信息仅供版本定位：`~/VLA` 当前提交 `605214d4b57ccf6b59d0a971d611ba821b85a3c4`。这不是服务器源码版本。

## 权限与验收缺口

| 待确认事项 | 当前状态 | 最小核对方式 |
| --- | --- | --- |
| 目标 checkpoint 的路径与格式 | PARTIAL | 用户指定 `lychee_v4_mix_20000`，目录有 Orbax 风格的 `params` 与元数据；模型配置仍待核对 |
| 目标归一化统计 | PARTIAL | 目标 checkpoint 有 `training_dataset` 与 `input` 两份文件；字段、维度、单位及实际使用哪份尚待核对 |
| checkpoint 与 π₀.₅ 配置及数据维度的兼容性 | UNKNOWN | 核对对应配置、输入输出维度和 `norm_stats.json`；不运行推理 |
| 权重及荔枝数据的使用和导出权限 | 用户确认已允许 | 2026-12-04 用户回复；实际文件访问与导出能力尚未测试 |
| 自定义训练、推理、SDK/ROS 控制权限 | 用户确认已允许 | 2026-12-04 用户回复；Day 1 仍不执行这些操作 |
| 实际训练环境与厂家平台 | PARTIAL | 候选 JAX 虚拟环境包版本已核对；实际运行命令、数据和厂家训练平台仍待确认 |
| GPU 空闲资源与作业归属 | UNKNOWN | 作业前另行确认；当前显存已大量占用 |

2026-12-05：用户确认服务器信息已收齐并要求进入下一步，因此将 Day 1 的基础环境与权限盘点记为 DONE。表中未核实的归一化维度、权重兼容性及服务器源码身份仍为 UNKNOWN，转入后续离线推理前核对；本次接受不代表已具备训练、推理或真机验收结果。
