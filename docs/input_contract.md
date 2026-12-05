# W01-D03 输入契约核对（2026-12-05）

范围：静态核对 `/home/wanzi/VLA` 的 TRON2 π₀.₅ 专用入口；本机合成数据做 shape/dtype 接口检查。随后从 GitHub 合入服务器交付文档、日志与目标 checkpoint 身份清单。服务器交付记录包含目标权重的离线自检；本机未取得完整权重或真实录制样本，也未重跑模型。

| 字段 | 客户端输入 / 训练样本 | 模型前处理 | 单位与语义 | 本次结果 |
| --- | --- | --- | --- | --- |
| `cam_high`、`cam_left_wrist`、`cam_right_wrist` | 服务请求各 `[3,H,W]`；交付文档称录制 NPZ 各 `[224,224,3] uint8`，客户端转置一次 | TRON2 适配器转 HWC，缩放至 `[224,224,3]`，转为 `[-1,1]` 浮点图像；模型编码为视觉 token | 像素；代码不做 RGB/BGR 转换，真实颜色顺序仍需画面核对 | 合成三路 `[3,224,224] uint8` 通过；真实样本形状来自服务器文档，未在本机读取原样本 |
| `state` | 交付文档称录制样本 `[18] float32` | 分位数归一化后离散化，写入文本提示词；另补零成 `[32]` | 0–6 左臂，7 左夹爪，8–14 右臂，15 右夹爪，16–17 头部；交付文档推断关节/头部为弧度、夹爪为 0–1，代码未校验单位 | 合成 shape/dtype 通过；服务器样本字段有记录，单位仍需训练/控制配置确认 |
| `prompt` | Python `str`；交付文档记录服务启动默认值为空、录制样本和真机客户端各有不同英文指令 | 清理文本，与离散化状态拼成 `Task: …, State: …; Action:`，分词后最长 200 token | 训练时实际使用的指令 UNKNOWN，必须与推理对齐 | 合成非空字符串通过；服务器文档列出样本字段，但未证明训练 prompt |
| 训练 `actions` / 推理输出 `actions` | 交付文档称录制动作 `[50,18] float32`；推理输出 `[50,18] float64` | 训练目标归一化并补零至 `[50,32]`；模型输出 32 维，反归一化后截取前 18 维 | 绝对目标；交付文档记录客户端 30 fps、底层 300 Hz；物理单位仍需配置核对 | 合成 `[50,18] float32` 通过；服务器日志有目标权重 `(50,18)` 有限值自检，本机未重跑 |
| `norm_stats.json` | 目标 checkpoint 中 `assets/training_dataset/` 与 `assets/input/` 各一份 | 服务器实际入口优先读取 `assets/training_dataset/`；两份文件内容相同 | `state`、`actions` 的 `mean/std/q01/q99` 各 18 维 | 本机核对两份文件 SHA-256 均为 `7d4223a3399b62e7ecb1d93d2e468958514a5077523e9d029354a301481efe61`，字段长度均为 18 |

## 本次验收

- `SYNTHETIC_INTERFACE_PASS`：用系统 Python/Numpy 创建三路 CHW `uint8` 图像、18 维 `float32` 状态、非空字符串提示词和 `[50,18] float32` 动作目标，断言 shape、dtype、有限值，并核对 CHW→HWC 与 18→32 维形状。此检查没有导入 OpenPI、加载权重或运行模型。
- 服务器交付文档记录：录制样本 `state [18] float32`、三路 `[224,224,3] uint8` 图像、`actions [50,18] float32`；交付日志显示目标权重加载、统计目录、输出 `[50,18]` 且有限值。本机没有原样本，未重复这些运行检查。
- GitHub checkpoint 身份清单列 49 个文件；仓库实际包含其中 9 个且哈希全部通过，缺少 `params/ocdbt.process_0/d/` 下的 40 个分片，不能用于加载或推理。
- 后续验收：获取完整权重时按 `SHA256SUMS` 核对全部 49 个文件；补录相机颜色顺序、训练 prompt、各关节单位与训练配置绑定。不要上传原始图像、权重或统计值。

## 代码依据

- `/home/wanzi/VLA/scripts/serve_tron2_jax.py`：专用入口、18D 配置、统计目录、录制 NPZ 格式及输出检查。
- `/home/wanzi/VLA/src/openpi/policies/tron2_policy.py`：相机名映射、CHW→HWC、18D 状态/动作约束。
- `/home/wanzi/VLA/src/openpi/transforms.py`、`src/openpi/models/tokenizer.py`、`src/openpi/models/pi0_config.py`：归一化、离散状态、token 长度及 32D/50 步模型规格。
- `/home/wanzi/VLA/docs/tron2_a4000_jax.md`、`docs/lychee_project_guide_cn.md`：旧部署的字段顺序、绝对动作及频率记录；不视为目标权重的实测结果。
- `server/information_2026-12-04.md`、`../evidence/server/2026-12-04/tron2-policy.log`、`../evidence/checkpoint-manifests/lychee_v4_mix_20000/`：此次从个人 GitHub 仓库合入的服务器交付记录、日志和不含完整权重的身份清单。
