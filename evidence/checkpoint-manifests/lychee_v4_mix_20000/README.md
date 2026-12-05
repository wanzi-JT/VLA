# lychee_v4_mix_20000 权重清单（不含数据分片）

本目录是 Orbax checkpoint 的“身份清单”，用于在不传输 12.4 GB 权重的情况下核对副本是否完整、是否被替换。**它不能用于推理**——`params/ocdbt.process_0/d/` 下的数据分片没有包含在内。

## 权重概况

| 项目 | 值 |
| --- | --- |
| checkpoint | `lychee_v4_mix_20000`（训练步数 20000） |
| 完整目录 | 49 个文件，12,440,841,544 字节（12.4 GB） |
| 格式 | Orbax Checkpoint（OCDBT） |
| 元数据时间 | `commit_timestamp` 2026-12-04 12:01:41（+08） |
| 单卡加载 | 已在 1× RTX A4000 上以 bfloat16 恢复并前向通过（`JAX_GPU_PASS`，2026-12-04 19:48:21） |
| 归一化 | `assets/training_dataset/norm_stats.json` 与 `assets/input/norm_stats.json` 内容相同，SHA-256 `7d4223a3…481efe61` |
| 分片信息 | `_sharding` 记录 4 设备 FSDP NamedSharding，单卡恢复已验证 |

## 本清单包含的文件

| 文件 | 用途 |
| --- | --- |
| `_CHECKPOINT_METADATA` | Orbax 顶层元数据（时间戳、handler） |
| `assets/training_dataset/norm_stats.json` | 训练归一化统计（实际加载的那份） |
| `assets/input/norm_stats.json` | 同内容副本 |
| `params/_METADATA` | 参数树元数据 |
| `params/manifest.ocdbt` | OCDBT 清单 |
| `params/_sharding` | 参数分片描述 |
| `params/array_metadatas/process_0` | 数组元数据（51 个叶子张量） |
| `params/d/0483…4040d` | 小数据块 |
| `params/ocdbt.process_0/manifest.ocdbt` | 数据分片清单 |
| `SHA256SUMS` | 完整 49 个文件的哈希清单（含未包含的大分片） |

## 未包含的内容

`params/ocdbt.process_0/d/` 下的 8 个大数据分片（合计约 12.4 GB 的绝大部分）不在本目录。获取完整权重请向项目负责人索取导出 tar 包，或从训练平台重新导出：

```text
checkpoint/lychee_v4_mix_20000/
├── params/ocdbt.process_0/d/44cf3c55…   ≈ 2.24 GB
├── params/ocdbt.process_0/d/36fa14ac…   ≈ 2.24 GB
├── params/ocdbt.process_0/d/880b1c55…   ≈ 1.12 GB
├── params/ocdbt.process_0/d/5a2e41b9…   ≈ 1.12 GB
├── params/ocdbt.process_0/d/17b2a5dd…   ≈ 0.98 GB
├── params/ocdbt.process_0/d/0bddb933…   ≈ 0.49 GB
├── params/ocdbt.process_0/d/67256aee…   ≈ 0.49 GB
└── params/ocdbt.process_0/d/c12ebf80…   ≈ 0.27 GB
```

## 校验方法

拿到完整权重目录后，把本目录的 `SHA256SUMS` 放进去执行：

```bash
cd /path/to/checkpoint/lychee_v4_mix_20000
sha256sum -c /path/to/SHA256SUMS
# 49 行应全部为 OK
```

任何一行 FAILED 都说明权重缺失、损坏或版本不一致，不要启动服务。

## 说明

- 清单只证明“副本与清单一致”，不证明权重来源合法或训练配置匹配。
- 该 checkpoint 的 tar 包名与导出 SHA-256 未留存，属于交接待补项。
