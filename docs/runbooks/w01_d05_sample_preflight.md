# W01-D05：训练前单样本加载检查

本清单只读服务器上的最终 18 维 LeRobot v3 导出，不启动训练、不加载权重、不连接机器人。Day 4 已确认数值列和视频文件存在；本步验证训练样本能否同时取得三路 RGB 图像、18 维状态、连续 50×18 动作和数据集任务文本。

## 先理解样本

起点 `t` 的观测是三路相机在 `t` 的帧与 `state[t]`，形状分别为 `(480,640,3)`、`(18,)`；监督目标是 `action[t:t+50]`，形状 `(50,18)`。30 fps 下动作块覆盖 50 个采样点，首尾间隔 `49/30 s`。代码按 episode 的视频 `from_timestamp` 加上 `t/fps` 选择帧，要求视频时间戳误差不超过四分之一帧；这是文件内对齐检查，不能证明传感器物理同步。脚本输出元数据，不保存或上传图像与动作值。

`meta/tasks.parquet` 的任务文本会原样进入报告。当前导出文本 `pick the lichi` 与此前确认的训练提示词 `Pick a lychee and place it into the basket.` 不同；即使样本加载通过，`prompt_matches_expected=false` 仍需查清实际训练配置。单条 episode 不提供独立验证集，重叠窗口也不能替代独立 episode。

## 服务器端执行

1. **确认仓库与数据身份。** 命令只读，预期个人仓库是 `wanzi-JT/VLA`，数据集 `info.json` SHA-256 为 `611c5bb930574120008b4ba1bbd6c32332b315c35870acdb1dbf33f00dcdcb15`。如果仓库尚未包含脚本，按既有双机同步流程快进拉取；有本地未提交改动时先检查，不强制重置。

   ```bash
   D5_REPO=/home/lizhi/VLA-wanzi-JT
   D5_DATA=/home/lizhi/Tron2_DSH/_d4_new3/lerobot_dataset
   git -C "$D5_REPO" remote -v
   git -C "$D5_REPO" status --short --branch
   sha256sum "$D5_DATA/meta/info.json"
   ```

2. **检查已有环境。** 命令不安装依赖。预期 Python 可导入 NumPy、PyArrow、PyAV；若某项缺失，记录 `BLOCKED`，不要修改现有训练环境。Day 4 的 `.venv-d04` 已确认 NumPy/PyArrow，PyAV 是否可用仍需实查。

   ```bash
   D5_PY=/home/lizhi/Tron2_DSH/.venv-d04/bin/python
   env -u PYTHONPATH "$D5_PY" -c 'import numpy, pyarrow, av; print("numpy", numpy.__version__, "pyarrow", pyarrow.__version__, "av", av.__version__)'
   ```

3. **只读加载一条样本。** 预期输出 `SAMPLE_LOAD_PASS`、三路 `uint8` RGB HWC 图像 `(480,640,3)`、state `(18,) float32`、action `(50,18) float32`、`is_pad=false`。目前预期 `prompt_matches_expected=false`，应如实保留。命令不会训练。

   ```bash
   cd "$D5_REPO"
   env -u PYTHONPATH "$D5_PY" scripts/check_d05_sample.py "$D5_DATA" --episode 0 --start-frame 0 --horizon 50
   ```

4. **记录结果。** 在 `docs/logs/server/` 新建 `w01_d05_<YYYYMMDD-HHMM>.md`，写运行时间、仓库 commit、脚本 SHA-256、数据 `info.json` SHA-256、Python/依赖版本、原命令与退出码、脱敏 JSON、`PASS/FAIL/BLOCKED`。不要上传 Parquet、MP4、图像、原始动作或凭据。另请核对数据来源/许可、目标权重实际训练数据版本、任务文本的配置来源，以及独立 train/validation/test episode 划分；未知即写 `UNKNOWN`。

## 判定与下一步

`SAMPLE_LOAD_PASS` 仅表示这个只读样本检查通过，**不是 OpenPI 训练 DataLoader 已接通**。当前实验室 `LeRobotV3Images` 只支持内嵌图像；后续必须明确接入外部视频读取器或经许可转换数据，并实测训练 DataLoader 的输出。完成数据版本、prompt、划分和读取器核对后，才能准备独立输出目录及有限步训练配置；训练启动按项目协作约定另行确认。
