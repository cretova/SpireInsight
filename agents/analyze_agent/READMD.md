# analyze_agent 目录说明

`analyze_agent` 是项目中的深度分析执行层。它接收 `main_agent` 规划好的结构化步骤，调用 Steam 评论检索结果、Neo4j 知识图谱、实体索引和 LLM 聚合能力，产出可审计的舆情证据包与最终分析文本。

## 主要职责

- 执行实体风评、实体关系、公告影响、整体趋势、玩家画像等分析任务。
- 管理分析过程中的运行缓存，例如评论母板、实体解析结果、工具输出和审计历史。
- 在最终聚合前后执行证据审查，避免把相关性、共现或趋势变化误写成强因果结论。
- 为 `main_agent` 的反思、补证据和运行指标采集提供结构化历史。

## 核心文件

### `analyze_agent.py`

核心类：`AnalyzeAgent`

主要功能：

- 初始化并持有 `search_agent_instance`、`neo4j_driver`、LLM、工具列表和运行时缓存。
- 将 `main_agent` 传入的计划文本拆成可执行步骤。
- 根据步骤识别目标工具，例如 `player_profile`、`module_EP`、`module_EE`、`module_EA`、`baseline_trend`、`evidence_judge`、`llm_aggregation`。
- 执行迭代式工作流，并记录每一步的输出、耗时、失败与重试信息。
- 对发现类任务进行 `discovery_probe`，从宽样本中提取候选实体、主题、证据评论和可追问方向。
- 在最终聚合阶段进行数据优先的整理，降低幻觉和无证据扩写风险。

重要方法：

- `execute_iterative_workflow(...)`：执行完整分析计划，是分析子图的主入口。
- `_get_tool_by_name(...)`：按工具名获取具体工具函数。
- `_split_plan_to_steps(...)`：把计划文本切分成步骤。
- `_expand_compound_steps(...)`：把复合步骤展开为原子工具步骤。
- `_tracked_llm_invoke(...)`：包装 LLM 调用并记录用量。
- `_run_two_stage_aggregation(...)`：执行数据整理和最终文本聚合。
- `_build_step_metrics_summary(...)`：从执行历史中汇总工具准确率、步骤数等指标。
- `_run_discovery_probe(...)`：执行无明确实体时的热点/候选对象发现。

### `player_profile.py`

输入模型：`PlayerProfileInputSchema`

主要函数：

- `run_player_profile_engine(...)`：拉取并整理 Steam 评论样本，返回 DataFrame 和结构化玩家画像。
- `_build_schema_overrides(...)`：把分析参数转换为搜索过滤条件。
- `_infer_keyword_terms(...)`：从问题中推断关键词或实体检索词。
- `_infer_playtime_filters(...)`：识别新玩家、老玩家、硬核玩家等游玩时长筛选。
- `_build_sample_health(...)`：判断样本量是否充足，并生成样本健康度说明。

该模块负责生成后续 EP/EE/PP 分析常用的评论母板。

### `ep_tool_aligned.py`

输入模型：`EPInputSchema`

主要函数：

- `run_ep_engine(...)`：执行实体舆情分析主流程。
- `_sentiment_slice(...)`：统计目标实体相关评论的情感切片。
- `_theme_extraction(...)`：抽取玩家讨论主题和证据评论。
- `_viral_review_slice(...)`：筛选高点赞、高热度评论。
- `_entity_match_payload(...)`：判断评论是否可以归因到目标实体。
- `_make_supporting_review_evidence(...)`：生成带证据等级的评论样本。

该模块关注“玩家怎么看某个实体”，输出实体级风评、主题、样例评论和归因说明。

### `ee_tool_aligned.py`

输入模型：`EEInputSchema`

主要函数：

- `run_ee_workflow(...)`：执行实体-实体关系分析。
- `_run_entity_neighbors_task(...)`：查找与某实体共同出现或伴随讨论的其他实体。
- `_run_pair_relation_task(...)`：分析两个给定实体之间的评论共现、PMI 和图谱关系。
- `_run_global_pairs_task(...)`：在宽样本中发现强共现实体对。
- `_compute_pmi_pairs(...)`：计算实体对共现强度。
- `_graph_pair_evidence(...)`：查询 Neo4j 图谱中的结构化关系证据。

输出需要区分评论共现、统计相关、图谱路径和因果推断边界。

### `ea_tool.py`

输入模型：`EAInputSchema`

主要函数：

- `run_ea_workflow(...)`：围绕公告、版本节点和实体评论窗口执行影响分析。
- `_search_reviews_for_window(...)`：按公告前后时间窗拉取评论。
- `_window_metrics(...)`：计算窗口内样本量、好评率、实体命中等指标。
- `_safe_llm_summary(...)`：基于结构化证据生成简短总结。

该模块常用于“某次更新/公告是否影响了某实体或整体风评”的问题。

### `baseline_trend_tool.py`

输入模型：`BaselineTrendInputSchema`

主要函数：

- `run_baseline_trend(...)`：计算整体评论趋势或实体相关趋势。
- `_resolve_windows(...)`：解析 before/after/recent 等时间窗口。
- `_window_metrics(...)`：计算窗口内评论数、好评率、负评率等。
- `_rate_delta(...)`：计算前后窗口指标变化。

它通常作为版本影响分析中的对照组，帮助区分实体局部变化和全局趋势。

### `pp_tool.py`

输入模型：`PPInputSchema`

主要函数：

- `run_pp_engine(...)`：执行玩家画像相关的统计分析。
- `_correlation_result(...)`：计算游玩时长、推荐状态、点赞数等变量之间的相关性。
- `_confidence_label(...)`：基于样本量和统计结果给出置信度标签。

### `entity_resolver.py`

输入模型：`EntityResolverInputSchema`

主要函数：

- `run_entity_resolver(...)`：把用户提及的别名、英文名、简称映射到项目内标准实体。
- `_local_bert_knn_align(...)`：使用本地语义近邻做候选召回。
- `_enrich_with_neo4j(...)`：用 Neo4j 节点信息补充实体描述、标签和关系。
- `_type_matches(...)`：检查实体类型是否满足用户或计划要求。

### `evidence_judge_tool.py`

输入模型：`EvidenceJudgeInputSchema`

主要函数：

- `run_evidence_judge(...)`：审查最终回答或证据包中的证据强度、样本不足、无数据、强因果表述等风险。
- `_extract_json_candidates(...)`：从工具输出中提取结构化 JSON。
- `_collect_numbers(...)`：收集样本量、比例、计数等关键数字。
- `_infer_final_evidence_status(...)`：推断证据是否充分。
- `_contains_strong_causal_language(...)`：检测强因果措辞。

### `check_agent_aligned.py`

核心类：`CheckAgent`

主要功能：

- 对每个分析步骤执行 deterministic audit 和可选 LLM audit。
- 记录工具是否按计划执行、输出是否有 JSON 证据、是否越权调用工具。
- 生成 `.json` 和 `.txt` 审计日志。
- 输出前端可展示的审计包。

重要方法：

- `audit_single_step(...)`：审计单个步骤。
- `log_record(...)`：记录审计结果。
- `generate_final_package(...)`：生成最终审计包和文本日志。
- `_attach_tool_identity_metrics(...)`：统计期望工具和实际工具是否一致。
- `_contains_strong_causal_claim_without_guardrail(...)`：检查无保护的强因果结论。

### `neo4j_search.py`

核心类：`Neo4jSearchTool`

主要方法：

- `from_env(...)`：从环境变量创建 Neo4j 连接。
- `health_check(...)`：检查连接健康状态。
- `query_node_description(...)`：查询实体节点描述。
- `query_relationship_between_entities_structured(...)`：查询两个实体之间的结构化关系。
- `query_entity_neighborhood(...)`：查询实体邻域。

## 运行产物

分析执行过程中会写入或影响以下目录：

- `agents/logs/audit_log_*.json` 和 `.txt`：CheckAgent 的审计日志。
- `agents/logs/main_agent_reflection_log.jsonl`：主 Agent 对分析结果的反思记录。
- `agents/logs/run_metrics.jsonl`：每轮执行的指标汇总。
- `agents/logs/llm_usage/llm_usage.jsonl`：LLM 调用用量记录。

## 注意事项

- EP、EE、Discovery 优先使用预计算字段 `aligned_entity_ids` 和 `sts2_entity_index.csv`，不应在批量评论上重新跑实体对齐。
- 共现、PMI、图谱路径只能作为关系线索，不能直接写成因果证明。
- 样本不足或无数据时，应让 `evidence_judge` 明确降级或拒绝强结论。
