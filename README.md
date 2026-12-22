# IsaacVision

本项目是《以撒的结合：忏悔》（The Binding of Isaac: Repentance）游戏 AI 的视觉前端：根据单帧游戏画面输出当前局内可见态势的结构化数据，用于后端完成完整单人局内决策。前端只输出单帧可见信息，不透视被遮挡、出画或隐藏状态，未知一律为 `null`；时序、运动、轨迹、阵营风险、历史、药丸功能与地图由后端负责。

当前单帧输出协议为 `schema_version = 2.0`，架构入口与模块职责保持不变。运行时维持既有直读白名单与 `ExternalValues` 三字段（`screen_playable`、`boss_hp_on_bottom`、`player_character_id`），不新增隐藏身份、内存或状态直读。数据集验收要求：每个入库任务样本的全部适用标签须 100% 自动生成并校验，不完整样本整样本拒绝，无人工标注或跳字段。目前已建立字段来源矩阵和静态检查，采集、自动出标与训练尚未实现。

- 架构总览见 [docs/architecture/README.md](docs/architecture/README.md)，决策覆盖表见 [docs/architecture/top_level.md](docs/architecture/top_level.md)。
- 输出协议与分类说明见 [docs/schema/README.md](docs/schema/README.md)。
- 自动标注规范见 [docs/architecture/automatic_labeling.md](docs/architecture/automatic_labeling.md)，标签来源定义见 [docs/architecture/label_sources.json](docs/architecture/label_sources.json)。
