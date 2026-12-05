# Codex 协作约定

本仓库的工作以 `PROJECT_PLAN.md` 为总体计划。每次开始先阅读计划、`PROGRESS.md`、`docs/decisions.md`、最新日志并检查 `git status`。

1. 一次只处理当前里程碑的一个小任务。操作前说明目的、文件、命令、预期结果和风险。
2. 解释关键代码和算法的输入、输出、shape、单位及意义，保留学习过程。
3. 优先只读。未经用户明确批准，不安装依赖、不使用 sudo、不修改系统或厂家环境、不启动长时间 GPU 训练、不删除数据、不连接或控制机器人、不推送远端。
4. 不编造运行结果、权重、公式、接口或路径；未知项标记 UNKNOWN/BLOCKED。
5. 代码变更附最小测试和实际结果；未运行则标记 NOT RUN。变更保持小且可回滚。
6. 记录上游 commit、依赖和数据版本、配置与随机种子。结束时更新进度和当日日志；重要决策写入 `docs/decisions.md`。
7. 本仓库远端是 `wanzi-JT/VLA`。实验室仓库 `SCAU-Smart-Orchard-Lab-402/VLA` 是另一工作树，不在此项目中提交或推送。
8. 文件归档与双机同步遵循 `docs/sync_workflow.md`：服务器新运行记录放 `docs/logs/server/`，脱敏证据放 `evidence/server/`，完整权重和原始录制样本不入库。移动文件后同步修正 README、进度、日志及相对链接。
