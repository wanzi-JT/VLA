# π₀.₆ / π\*₀.₆ RECAP 复现项目主计划

版本：v0.1 \| 初始状态：未开始验收 \| 维护方式：Git + Codex

## 1. 项目目标与边界

以 OpenPI 的 π₀.₅ 为基线，复现 π*₀.₆ 论文中 RECAP 的关键策略改进机制，最终在 TRON 2 双臂荔枝采摘任务上验证。先完成独立推理、微调和离线策略改进，再考虑真机迭代。基于 π₀.₅ 的实现应称为 RECAP-inspired reproduction，不宣称等同于官方 π₀.₆ 或 π*₀.₆。官方代码、权重和第三方实现的当前可用性须在启动时核实。

已知条件（用户提供）：TRON 2、GPU 服务器、LeRobot 数据、厂家训练平台；服务器系统及 GPU 配置待实测；自主训练源码、权重导出、SDK 控制权限待确认。每周暂按 15--20 小时、12 周安排，属于估算而非承诺。

## 2. 技术路线

基线模型 → 数据读取与时间对齐 → 独立推理 → SFT 冒烟训练 → 采集成功/失败/人工纠正轨迹 → Reward/Return → Value Function → Advantage → Advantage Conditioning → 策略更新 → 离线评估 → 安全真机验证 → 数据回流。

优先选 PyTorch 作为自主开发框架；若实际可用基线或权重要求 JAX，则先沿用 JAX，不同时维护两套实现。任何框架迁移需单独验证数值和接口一致性。

参考入口（启动时核实版本与许可证）：

-   OpenPI：https://github.com/Physical-Intelligence/openpi
-   π\*₀.₆ 论文：https://arxiv.org/abs/2511.14759
-   官方介绍：https://www.pi.website/blog/pistar06
-   LeRobot：https://github.com/huggingface/lerobot

## 3. 里程碑与验收

  ---------------------------------------------------------------------------------------------------------
  周次                    任务                               验收证据
  ----------------------- ---------------------------------- ----------------------------------------------
  1                       环境盘点、权限确认、固定源码版本   环境报告、接口清单、commit SHA

  2                       基线推理与微调冒烟测试             输入输出 shape、有限 loss、可重载 checkpoint

  3                       LeRobot 数据审计与转换             字段映射、单位、帧率、时间对齐报告

  4                       轨迹记录及奖励规范                 成功/失败/干预样例、数据验证脚本

  5                       Return 与 Value 数据构造           手算对照、终止与截断测试

  6                       Value Function 训练                独立验证集指标、价值曲线、保存与重载

  7                       Advantage 与条件标签               公式出处、阈值记录、标签分布与单元测试

  8                       条件化策略输入改造                 条件输入可追踪、维度与 mask 测试

  9                       条件化策略训练                     可复现训练配置、离线评估、消融结果

  10                      仿真或离线回放、真机接口验证       动作单位、限位、超时与急停验收

  11                      真机数据回流与一轮策略更新         经批准的实验记录、前后模型版本

  12                      对照实验与总结                     指标表、失败分析、复现说明
  ---------------------------------------------------------------------------------------------------------

每周结束复盘；未通过验收不自动进入依赖该阶段的下一阶段。权限或算力不足时允许改为离线验证，并明确标记未完成真机验证。

## 4. 第一周详细执行计划

### Day 1：只读环境检查（当前任务）

在 GPU 服务器终端执行；若通过 SSH 操作，先确认 hostname。禁止安装软件、升级驱动、修改厂家环境或启动训练。

``` bash
hostname
whoami
pwd
nvidia-smi
nvcc --version
lsb_release -a
lscpu
free -h
df -h
python3 --version
which python3
conda env list
python3 -m pip list | grep -Ei 'torch|jax|flax|optax|orbax|lerobot'
```

若 nvcc、conda 或 pip 不存在，记录原始错误，不擅自安装。nvidia-smi 的 CUDA 版本代表驱动支持能力，不等同于已安装 Toolkit。框架包存在也不证明厂家实际使用该框架。

在授权目录内查找权重，不进行全盘扫描：

``` bash
ls -lah ~
find ~ -maxdepth 5 -type d \( -iname '*checkpoint*' -o -iname '*openpi*' -o -iname '*pi05*' \) 2>/dev/null
find ~ -maxdepth 6 -type f \( -name '*.safetensors' -o -name '*.pt' -o -name '*.pth' -o -name '_CHECKPOINT_METADATA' \) 2>/dev/null | head -50
```

如有权限，可用 docker ps 查看容器，用 ps 查看训练进程；不要将含 token、账号、内部地址的完整输出提交到 GitHub。

-   [ ] GPU 型号、数量、显存、占用
-   [ ] 驱动、CUDA Toolkit、系统、CPU、RAM、磁盘
-   [ ] Python 解释器与实际训练环境
-   [ ] checkpoint 路径、格式、归一化参数及导出权限
-   [ ] JAX/PyTorch 实际使用情况（无法确认则标记 UNKNOWN）
-   [ ] 厂家是否允许自定义训练、推理、SDK/ROS 控制及数据导出

产出：docs/environment.md。记录命令、脱敏结果、结论、待确认事项。若训练发生在厂家云端，本地找不到权重并不代表权重不存在。

### Day 2：独立工程与版本固定

确认网络、磁盘配额、管理员许可后，在个人工作目录克隆 OpenPI；记录 git rev-parse HEAD。根据该版本 README 建立独立虚拟环境，不改系统 Python 或厂家容器。建立自己的项目仓库；上游源码使用固定 commit 的独立 checkout 或 submodule，避免混淆许可证和仓库历史。

### Day 3：推理链路

使用官方支持的示例和兼容权重完成离线推理；打印 image/state/prompt/action chunk 的 shape、dtype、单位和延迟。禁止向真实机器人发送动作。若无兼容权重，先测试数据接口并记录阻塞。

### Day 4：数据链路

读取一条获准使用的 LeRobot episode，核对版本、相机名称、时间戳、FPS、state/action 字段、关节顺序、夹爪定义、归一化和动作块边界。保存脱敏字段表与统计，不上传原始数据。

### Day 5：训练冒烟测试

经算力使用许可后，用少量数据和独立输出目录测试有限步训练；记录 batch size、显存峰值、loss、训练耗时和 checkpoint 重载结果。先确认 GPU 空闲，不终止其他用户进程。loss 下降不代表模型已具备真机能力。

### Day 6：论文与算法

阅读 RECAP 论文的奖励、价值函数、优势估计、条件化策略及迭代流程；将公式编号、变量含义、张量形状、实现位置写入 docs/algorithm.md。区分论文原式和简化实验假设。

### Day 7：周复盘

整理调用链、已验证接口、未解决问题、下一周任务。更新进度表，提交可复现代码及测试。未完成项保留，不虚报。

## 5. 核心模块开发规范

以下为拟建模块，非现有 OpenPI 文件：

  -----------------------------------------------------------------------------------------
  模块                    职责                               最小测试
  ----------------------- ---------------------------------- ------------------------------
  data_adapter            LeRobot 数据映射、切片、时间对齐   shape、单位、边界、缺帧

  rewards                 奖励与终止标记                     成功、失败、截断、干预

  returns                 按论文定义构造回报                 短轨迹手算对照

  value                   价值模型训练与推理                 过拟合小样本、独立验证、重载

  advantage               优势估计及条件标签                 数值对照、阈值与标签分布

  policy_conditioning     条件化策略训练及推理               条件输入、mask、消融

  rollout                 数据回流及机器人接口               离线回放、超时、限位、急停

  evaluation              指标统计与实验比较                 固定样例的统计一致性
  -----------------------------------------------------------------------------------------

奖励定义、价值模型结构、优势公式、条件编码须先核对论文，不擅自把简化公式称为官方实现。不能直接将整条成功轨迹全部标为正优势、失败轨迹全部标为负优势。

## 6. 实验设计

主要问题：腕部相机接近果梗时遮挡，夹空后模型无法判断是否成功。RECAP 不保证解决不可观测问题；应将视觉/传感改进与算法改进分别控制变量。

对照组：A 成功示教 SFT；B 成功及有效纠正动作 SFT（不把无效动作无差别作为模仿目标）；C 离线 RECAP；D RECAP 迭代更新。尽量统一基础权重、观测、数据预算、训练预算、测试场景和随机种子；记录不能统一的因素。训练/验证/测试按 episode 或场景划分，防止相邻帧泄漏。

指标：采摘成功率、首次夹取成功率、失败恢复率、平均耗时、人工干预次数。明确每个指标的分母及失败判据，报告试验次数和不确定性。真机试验必须经实验室批准，先低速、限位、无剪切危险动作测试，现场具备急停与人工监护。

## 7. GitHub 项目结构（建议）

``` text
recap-reproduction/
├── README.md
├── PROJECT_PLAN.md
├── AGENTS.md
├── PROGRESS.md
├── .gitignore
├── docs/
│   ├── environment.md
│   ├── algorithm.md
│   ├── data_schema.md
│   ├── decisions.md
│   ├── sync_workflow.md
│   ├── runbooks/
│   ├── server/
│   └── logs/
├── evidence/             # 脱敏日志与不含权重分片的身份清单
├── configs/
├── scripts/
├── src/recap/
├── tests/
└── experiments/
```

PROJECT_PLAN.md 为本文件；PROGRESS.md 记录实际进度；AGENTS.md 保存 Codex 持续协作指令。docs/logs/YYYY-MM-DD.md 记录每日操作，服务器新运行记录放 docs/logs/server/。docs/sync_workflow.md 说明双机同步与目录规则。experiments 只保存脱敏配置、指标和小型报告。原始视频、数据、权重、虚拟环境、缓存、密钥和厂家私有代码不进入 Git；仓库建议先设为 Private，并确认实验室知识产权和数据权限。不要提交服务器地址、用户名或认证信息。

建议 .gitignore 覆盖 .env、.venv/、**pycache**/、data/、datasets/、checkpoint/、checkpoints/、outputs/、*.npz、*.tar、*.safetensors、*.pt、*.pth、*.mp4；提交前仍须人工检查 git diff --cached。

提交示例：docs: record day 1 environment audit；feat: add return calculation；test: verify episode boundaries。每次完成一个可验证任务后提交，禁止自动 push、force push 或覆盖他人工作。由用户确认后推送到已授权的远端。

## 8. Codex 协作约定（可复制至 AGENTS.md）

1.  每次开始先读取 PROJECT_PLAN.md、PROGRESS.md、docs/decisions.md（如存在）及最新日志，并查看 git status；不要假设历史任务已完成。
2.  一次只执行当前里程碑中的一个小任务。先说明目的、涉及文件、执行命令、预期结果及风险，再进行操作。
3.  用户 Python 基础仍在提升；解释关键代码的输入、输出、shape、单位和算法意义，保留学习过程，不只交付黑盒脚本。
4.  优先只读检查。未经用户明确批准，不安装依赖、不使用 sudo、不修改系统/厂家环境、不启动长时间 GPU 训练、不删除数据、不连接或控制真机、不推送远端。
5.  不编造运行结果、模型权重、论文公式、接口或文件路径。缺少权限或依赖时标记 BLOCKED，提出最小确认步骤。
6.  每次代码变更附最小测试和实际执行结果；未运行写 NOT RUN。不要为了通过测试而隐藏错误或修改验收标准。
7.  保持变更小且可回滚；记录上游 commit、依赖版本、配置、随机种子及数据版本。避免无关重构。
8.  任务结束更新 PROGRESS.md 与当日日志；重要技术决策写入 docs/decisions.md，区分事实、假设和待验证结论。计划变更需用户确认。

## 9. 进度记录模板

状态：TODO / IN_PROGRESS / DONE / BLOCKED。DONE 必须附验收证据。

  ID        任务             状态   证据/阻塞
  --------- ---------------- ------ ----------------
  W01-D01   环境与权限盘点   TODO   待服务器实测
  W01-D02   独立工程         TODO   依赖 D01
  W01-D03   离线推理         TODO   依赖兼容权重
  W01-D04   数据审计         TODO   依赖数据访问
  W01-D05   训练冒烟         TODO   依赖环境与算力
  W01-D06   论文公式映射     TODO   可并行
  W01-D07   周复盘           TODO   待执行

每日日志模板：日期；任务 ID；目标；执行命令（脱敏）；修改文件；实际结果；测试证据；问题与解决；下一步；commit SHA。

## 10. 启动指令

交给 Codex：请先阅读 PROJECT_PLAN.md，按第 8 节协作约定执行 W01-D01。先检查当前终端是否为 GPU 服务器，只进行只读环境检查，生成脱敏的 docs/environment.md 和 PROGRESS.md。不要安装软件、启动训练或修改厂家环境。每一步解释命令及结果；无法确认的权限和路径标记 UNKNOWN/BLOCKED，等待我确认后再进入 Day 2。
