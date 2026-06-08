# main_agent 目录说明

`main_agent` 是整个《杀戮尖塔 2》舆情分析系统的调度层。它不直接做底层统计，而是负责理解用户请求、拆分任务、识别意图、规划工具链、调用 `AnalyzeAgent`，并在拿到结果后进行反思、补证据和最终回答整合。

## 主要职责

- 将自然语言问题拆成一个或多个原子任务。
- 判断任务类型，例如实体风评、实体关系、版本影响、整体趋势、热点发现等。
- 根据 intent policy 限制每类问题可使用的工具。
- 生成结构化执行计划，并交给 `analyze_agent` 执行。
- 检查分析结果是否需要补证据、重规划、澄清或停止。
- 保存短期会话记忆、反思日志和运行指标。

## 核心文件

### `main_agent.py`

核心类：`MainOrchestratorAgent`

主要数据模型：

- `AtomicTaskSchema`：单个原子任务，包含任务 ID、问题、类型提示和约束。
- `RequestInterpretationSchema`：用户请求解释结果，包含是否拒答、是否澄清、原子任务列表等。
- `ExecutionPlanSchema`：工具执行计划，包含模板、风险等级、目标实体、步骤列表和合成要求。
- `SingleStepSchema`：执行计划中的单个步骤。
- `ExecutionObservationSchema`：分析子图返回后的观察结果。
- `ReflectionSchema`：反思决策，决定 final、continue、replan、ask_clarification 或 stop_insufficient。

重要方法：

- `run(...)`：主入口，接收用户请求并返回最终回答。
- `_run_impl(...)`：执行完整编排逻辑，包括解释、规划、执行、反思、写指标。
- `_interpret_request(...)`：用 LLM 解释请求并拆分原子任务。
- `_normalize_intent_name(...)`：统一 intent 命名。
- `_policy_for_intent(...)`：返回某类意图允许或禁止的工具。
- `_build_or_generate_plan_for_task(...)`：为单个任务生成或修正规划。
- `_sanitize_plan_by_policy(...)`：确保计划不越过 policy 边界。
- `_execute_analysis_subgraph(...)`：调用 `AnalyzeAgent` 执行分析计划。
- `_reflect_after_observation(...)`：根据分析输出判断是否需要补充证据。
- `_build_supplement_plan_from_reflection(...)`：反思后生成补证据计划。
- `_merge_multi_task_results(...)`：合并多个原子任务的回答。
- `_write_run_metrics_best_effort(...)`：尽力写入运行指标。
- `rewrite_single_step(...)`：当某一步失败时，基于失败原因重写步骤。

该文件还包含多类辅助逻辑：

- 实体处理：`_filter_concrete_entities(...)`、`_align_task_question_entities(...)`、`_resolve_entity_ids_for_request(...)`。
- EE 计划归一化：`_infer_ee_task_from_question(...)`、`_normalize_ee_fields_in_plan(...)`。
- 发现类任务处理：`_build_discovery_probe_plan(...)`、`_make_discovery_filter_query(...)`。
- 会话记忆：`_rewrite_contextual_query(...)`、`_save_short_conversation_turn(...)`、`_load_memory_context(...)`。
- 反思日志：`_log_reflection_event(...)`。

### `intent_router.py`

核心类：`IntentRouter`

主要功能：

- 使用种子样本和相似度模型对用户问题做 open-set intent 分类。
- 输出 intent、置信度、匹配样本和 warning。
- 辅助 `main_agent` 校验 LLM 给出的任务类型提示。

重要方法：

- `classify(...)`：对 query 分类。
- `_load_seed_data(...)`：加载 intent 种子数据。

### `entity_alignment_tool.py`

核心类：`DynamicEntityAligner`

主要功能：

- 将用户输入中的实体别名、简称、英文名或模糊称呼映射到标准实体名。
- 结合语义向量、词面相似度、种子实体和可选 NER 提取结果。
- 为请求改写和工具输入提供标准实体。

重要函数：

- `entity_alignment_detail(...)`：返回实体对齐详情，包括候选、映射、置信度和规范化请求。
- `entity_alignment(...)`：返回标准实体名列表。
- `enhance_question_entities(...)`：增强单个问题中的实体信息。
- `enhance_questions_entities(...)`：批量增强多个问题。
- `_build_normalized_request(...)`：基于实体映射重写请求。

### `entity_frequency_tool.py`

主要函数：

- `get_top_entities_from_search_results(...)`：从搜索结果 JSON 中统计高频实体，常用于请求改写或发现类任务的候选实体提示。

### `memory_store.py`

核心类：

- `JsonlMemoryStore`：简单 JSONL 长期记忆存储。
- `ShortConversationMemoryStore`：短期会话记忆，按 session 保存最近对话轮次。

重要方法：

- `append(...)`：追加记忆记录。
- `recent(...)`：读取最近记录。
- `create_session(...)`：创建短期会话。
- `append_turn(...)`：向指定 session 追加一轮对话。
- `list_sessions(...)`、`get_session(...)`：读取会话状态。

### `main_agent_skill.md`

该文件是 Main Agent 的规划规范说明，定义：

- 总体流程：Request Interpreter -> IntentRouter -> Policy -> Planner -> AnalyzeAgent -> Reflection。
- `ExecutionPlanSchema` 的输出格式。
- 可用 target module。
- 不同 intent 对应的默认工具链。
- 因果风险、证据审查、实体关系补挖和 discovery 任务边界。

当前文件在 PowerShell 默认输出中可能显示乱码，实际维护时建议用 UTF-8 编辑器打开。

## 典型工作流

1. 用户提问。
2. `MainOrchestratorAgent.run(...)` 解释并拆分任务。
3. `IntentRouter` 校验意图。
4. `main_agent` 根据 policy 生成工具链计划。
5. `AnalyzeAgent` 执行具体分析工具。
6. `main_agent` 读取观察结果并反思是否补证据。
7. 生成最终回答并写入 metrics、reflection log 和审计日志路径。

## 注意事项

- `main_agent` 是权限和流程边界的核心，不应让 Planner 自由调用 policy 外工具。
- 实体风评和版本影响类任务通常需要 `evidence_judge`。
- Discovery 任务只做候选发现，不应自动升级成完整风评分析。
- 反思补证据应在同一 intent policy 内完成，不能改变用户原始问题目标。
