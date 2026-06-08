# metrics 目录说明

`metrics` 负责把一次舆情分析运行过程转成结构化指标，便于后续评估系统质量、耗时、成本、工具调用准确率和证据安全性。它既服务于离线评估，也服务于排查线上单次回答的问题。

## 主要职责

- 定义统一的运行指标 schema。
- 从 `main_agent`、`analyze_agent`、`check_agent` 和审计日志中收集指标。
- 统计步骤执行、工具准确率、证据审查、无数据处理、延迟和成本。
- 写入 `agents/logs/run_metrics.jsonl` 和 `agents/logs/run_metrics/{run_id}.json`。
- 记录 LLM 调用 token 和成本估算。

## 核心文件

### `run_metrics_schema.py`

主要数据模型：

- `LatencyMetrics`：耗时指标，包括总耗时、主流程耗时、初始化耗时、步骤耗时等。
- `StepMetrics`：步骤指标，包括计划步骤数、执行步骤数、工具调用数、重试数、反思状态等。
- `ToolAccuracyMetrics`：工具准确率指标，包括 expected tool 与 actual tool 的匹配数量和错配列表。
- `EvidenceJudgeMetrics`：证据审查指标，包括 evidence judge 是否存在、是否在聚合前执行、最终证据状态、因果强度、弱结论数等。
- `NoDataMetrics`：无数据和低样本处理指标。
- `CostMetrics`：token、估算成本、LLM 调用数、错误数和成本来源。
- `RunMetricsSchema`：一次完整请求的顶层指标对象。

重要方法：

- `RunMetricsSchema.to_dict(...)`：把 Pydantic 模型转换为普通 dict，便于写 JSON。

### `metrics_collector.py`

主要功能：

- 从运行对象、审计日志、最终回答和 LLM tracker 中提取指标。
- 尽量兼容不同对象形态，使用 best-effort 方式收集可用数据。

重要函数：

- `collect_run_metrics(...)`：主入口，返回 `RunMetricsSchema`。
- `_collect_tool_accuracy(...)`：统计工具调用是否符合计划。
- `_collect_evidence_judge(...)`：收集证据审查相关指标。
- `_collect_steps(...)`：统计计划、执行、重试、反思等步骤指标。
- `_collect_latency(...)`：收集总耗时和步骤耗时。
- `_collect_no_data(...)`：判断无数据、低样本和拒答是否处理正确。
- `_collect_cost(...)`：统计 token、成本和 LLM 调用次数。
- `_get_llm_usage_summary(...)`：从 LLM tracker 获取调用汇总。
- `_extract_json_blocks(...)`：从文本输出中提取 JSON 证据块。

### `metrics_writer.py`

核心类：`MetricsWriter`

主要功能：

- 把单次运行指标写入总 JSONL 和单独 JSON 文件。
- 读取最近指标并做简要汇总。

重要方法和函数：

- `MetricsWriter.write(...)`：写入指标，返回写入路径。
- `MetricsWriter.load_recent(...)`：读取最近若干条指标。
- `MetricsWriter.summarize_recent(...)`：汇总近期成功率、平均耗时、平均成本等。
- `write_run_metrics(...)`：便捷函数，供主流程直接调用。

默认写入位置：

- `agents/logs/run_metrics.jsonl`
- `agents/logs/run_metrics/{run_id}.json`

### `llm_usage_tracker.py`

核心类：

- `LLMCallRecord`：单次 LLM 调用记录。
- `LLMUsageTracker`：LLM 用量追踪器。

主要功能：

- 包装 LLM 调用，记录 prompt、response、token 和成本。
- 支持从 provider response 中提取 usage。
- 在 provider 没有返回 token 时做粗略估算。
- 汇总调用次数、错误次数、输入/输出 token 和估算成本。
- 写入 `agents/logs/llm_usage/llm_usage.jsonl`。

重要方法：

- `tracked_invoke(...)`：执行并追踪一次 LLM 调用。
- `add_record(...)`：手动追加调用记录。
- `summary(...)`：返回累计用量摘要。
- `write_jsonl(...)`：把调用记录写入 JSONL。
- `estimate_tokens(...)`：粗略估算 token 数。
- `estimate_cost(...)`：根据价格估算调用成本。

### `__init__.py`

导出 metrics 目录的公共接口，方便其他模块导入。

## 指标使用场景

- 评估一次回答是否端到端成功。
- 检查 evidence judge 是否在最终聚合前执行。
- 发现 Planner 规划工具和实际执行工具不一致的问题。
- 分析某类 intent 的平均耗时和成本。
- 统计无数据、低样本、强因果风险处理是否正确。

## 注意事项

- 指标采集是 best-effort 设计，缺字段时通常返回 `null` 或默认值，而不是中断主流程。
- 成本字段可能来自 provider usage，也可能来自本地估算，需查看 `pricing_source` 和 `estimation_quality`。
- `end_to_end_success=false` 不一定代表程序崩溃，也可能是证据不足、工具错配或规则审查未通过。
