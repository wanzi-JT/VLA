# OpenPI 上游版本

来源：https://github.com/Physical-Intelligence/openpi
本机独立副本：~/openpi-recap
固定提交：215abfb217dbac7d5f1273282331b9b1866c0479
ALOHA 子模块：d1dc83afd89ded4379851257fe5d85632d31d5ec
LIBERO 子模块：f78abd68ee283de9f9be3c8f7e2a9ad60246e95c

已创建隔离虚拟环境：Python 3.11.18；uv 0.13.10；目录 `~/openpi-recap/.venv`。
尚未运行 `uv sync`，未安装项目依赖；训练和推理均未运行。

环境检查：`~/.local/bin/python3.11` 是 uv 管理解释器；虚拟环境 `include-system-site-packages = false`。当前 shell 的 `PYTHONPATH` 指向 ROS Noetic 目录；用 `env -u PYTHONPATH` 检查后，新环境内已安装的第三方发行包为 0。后续运行 OpenPI 时应先清除该变量，避免混入 ROS 的 Python 路径。
