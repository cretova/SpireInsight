# search_agent 目录说明

`search_agent` 是项目的数据检索层，主要负责从 Steam 评论向量库、实体索引和公告知识库中检索分析所需的原始证据。上层 `player_profile`、EP、EE、EA 和趋势分析都依赖这里提供的评论样本或公告片段。

## 主要职责

- 将自然语言检索请求解析为结构化 Steam 评论查询参数。
- 根据时间、语言、推荐状态、游玩时长、实体 ID、关键词等条件检索评论。
- 使用向量召回和物理过滤组合构建 DataFrame。
- 加载和解析 `sts2_entity_index.csv`，将实体名与实体 ID 互相转换。
- 检索公告/版本更新知识库片段，并按公告来源聚合。

## 核心文件

### `steam_search_agent.py`

核心类：`SteamReviewSearchAgent`

输入模型：`SteamReviewSearchSchema`

主要功能：

- 使用 LLM 从自然语言请求中抽取检索参数。
- 构建时间过滤、实体过滤、文本向量检索和排序逻辑。
- 返回 Pandas DataFrame，供后续分析模块复用。

重要方法：

- `run(...)`：主入口，接收自然语言请求和可选 schema 覆盖参数，返回评论 DataFrame。
- `_extract_parameters(...)`：将自然语言请求解析为 `SteamReviewSearchSchema`。
- `_apply_schema_overrides(...)`：用上层工具传入的覆盖参数修正检索 schema。
- `_vectorize_text(...)`：将查询文本转换为向量。
- `_parse_datetime_to_timestamp(...)`：解析日期时间条件。
- `_build_time_filter(...)`：构建时间过滤表达式。
- `_execute_physical_search(...)`：执行实际评论检索和过滤。

`SteamReviewSearchSchema` 常见字段包括：

- `search_query`：检索文本。
- `filter_query`：自然语言过滤说明。
- `start_date` / `end_date`：时间范围。
- `time_zone`：日期解释时区。
- `limit`：最大返回条数。
- `recommended`：是否好评/差评筛选。
- `min_playtime_hours` / `max_playtime_hours`：游玩时长范围。
- `entity_ids`：预计算实体 ID 过滤。

### `entity_index.py`

主要功能：

- 加载本地实体索引 CSV。
- 根据中文名、英文名、别名或 ID 解析实体。
- 把评论中的 `aligned_entity_ids` 转换为可读实体名。
- 提供索引健康检查和 debug 信息。

重要函数：

- `load_entity_index(...)`：加载 `sts2_entity_index.csv` 并构建多种映射。
- `resolve_entity_ids(...)`：把实体名或别名解析为实体 ID 列表。
- `coerce_int_list(...)`：把字符串、列表等输入统一成 int list。
- `ids_to_entity_records(...)`：把 ID 列表映射为实体完整记录。
- `ids_to_entity_names(...)`：把 ID 列表映射为标准中文名。
- `index_status(...)`：返回索引文件状态和记录数量。
- `get_entity_index_debug(...)`：返回实体索引调试信息。

### `search_kb.py`

核心配置类：`DifyKBConfig`

主要功能：

- 从 Dify 知识库检索公告、更新日志或版本说明片段。
- 将检索结果按公告来源合并，减少重复片段。
- 结合 Neo4j 或实体别名解析，把中文实体名转换为更适合公告检索的关键词。

重要函数：

- `DifyKBConfig.from_env(...)`：从环境变量读取 Dify API 配置。
- `DifyKBConfig.validate(...)`：检查配置是否完整。
- `parse_announcement_date(...)`：从公告来源名中解析日期。
- `resolve_entity_keyword(...)`：解析实体对应的公告检索关键词。
- `search_segments(...)`：调用知识库检索片段。
- `collapse_segments_by_source(...)`：按来源文档聚合片段。
- `search_announcements_for_entity(...)`：围绕实体检索公告并输出结构化结果。

### `sts2_entity_index.csv`

本地实体索引表。运行时用于：

- 将 `aligned_entity_ids` 映射为实体名。
- 支持实体过滤检索。
- 支持 EP/EE/Discovery 从预计算实体字段中读取评论级实体。

## 典型调用路径

- `main_agent` 规划任务。
- `analyze_agent.player_profile` 调用 `SteamReviewSearchAgent.run(...)` 拉取评论母板。
- EP/EE/PP/趋势工具复用 DataFrame 或在必要时再次检索。
- EA 工具通过 `search_kb.py` 检索公告，再用 Steam 评论检索做公告前后窗口对照。

## 注意事项

- 批量评论分析应优先使用入库时预计算的 `aligned_entity_ids`，减少运行时实体对齐成本。
- 时间条件需要注意 `time_zone`，否则日期窗口边界可能偏移。
- 公告检索依赖 Dify 环境变量配置；配置缺失时应返回清晰 warning，而不是静默失败。
