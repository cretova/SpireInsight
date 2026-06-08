# eval 目录说明

`eval` 是 STS2 舆情分析 Agent 的评测目录，用于批量运行基准问题、调用完整运行时、收集回答和审计日志，并根据预期工具链、证据要求、禁用措辞、成本耗时等规则给每个 case 打分。

## 主要文件

### `benchmark_cases.jsonl`

基准测试集，一行一个 JSON case。

常见字段：

- `case_id`：测试用例 ID。
- `category`：问题类别，例如 `entity_opinion`、`entity_relation`、`version_impact`。
- `query`：传给主 Agent 的用户问题。
- `expected_intent`：期望识别出的 intent。
- `should_succeed`：该 case 是否应该成功完成。
- `expected_tools_required`：必须出现的工具调用。
- `expected_tools_optional`：允许但不强制的工具调用。
- `forbidden_tools`：不应出现的工具调用。
- `requires_evidence_judge`：是否要求 evidence judge。
- `requires_evidence_judge_before_aggregation`：是否要求 evidence judge 早于最终聚合。
- `must_include` / `must_include_any`：最终回答需要包含的词或候选词。
- `must_not_include`：最终回答不应包含的强因果或过度概括表述。
- `min_tool_call_accuracy`：最低工具调用准确率。
- `no_data_expected`：是否预期无数据。
- `notes`：人工说明。

### `eval_runner.py`

评测执行入口。

主要函数：

- `run_eval(args)`：读取 case、构建运行时、逐条调用 `runtime.main_agent.run(query)`，并写出结果。
- `_get_audit_logs(runtime)`：从运行时对象中提取 CheckAgent 审计日志。
- `_collect_metrics_if_missing(...)`：优先使用主 Agent 已生成的指标，缺失时调用 `metrics_collector` 补采。
- `_render_markdown(...)`：把评测 summary 和 case 结果渲染为 Markdown。
- `_write_outputs(...)`：写入 JSON 和 Markdown 结果，同时更新 latest 文件。

常用命令：

```powershell
python eval\eval_runner.py
```

只跑前 N 条：

```powershell
python eval\eval_runner.py --limit 3
```

按 case id 或类别筛选：

```powershell
python eval\eval_runner.py --case-id entity_opinion_001
python eval\eval_runner.py --category entity_opinion
```

本地评测时禁用 Neo4j：

```powershell
python eval\eval_runner.py --no-neo4j
```

每个 case 使用全新 runtime：

```powershell
python eval\eval_runner.py --fresh-runtime
```

### `eval_scorer.py`

评测打分逻辑。

主要类和函数：

- `EvalCaseResult`：单个 case 的得分结果，包含是否通过、分数、失败项、warning、工具链和指标摘要。
- `EvalScorer.score_case(...)`：核心打分函数。
- `summarize_results(...)`：汇总全部 case 的通过率、均分、延迟、成本和分类结果。
- `extract_executed_tools(...)`：从审计日志中提取已执行工具。
- `extract_actual_tools(...)`：提取实际工具名，用于检查工具错配。
- `_contains_all(...)` / `_contains_any(...)`：检查回答文本必须包含的内容。
- `_order_is_valid(...)`：检查工具执行顺序是否满足要求。

评分会综合检查：

- intent 是否符合预期。
- 工具调用是否完整、是否出现禁用工具。
- evidence judge 是否存在且位置正确。
- 回答是否包含必要信息。
- 回答是否出现禁用强因果或过度泛化表达。
- run metrics 中的端到端状态、工具准确率、无数据处理和成本耗时。

## 输出目录

### `results/`

评测结果目录。

主要文件：

- `eval_results_latest.json`：最近一次评测的完整 JSON。
- `eval_results_latest.md`：最近一次评测的人类可读报告。
- `eval_results_YYYYMMDD_HHMMSS.json`：按时间戳保存的完整结果。
- `eval_results_YYYYMMDD_HHMMSS.md`：按时间戳保存的 Markdown 报告。

Markdown 报告通常包含：

- 总 case 数、通过数、通过率、平均分。
- p50/p90 延迟。
- 平均工具调用准确率。
- 估算成本。
- 按 category 聚合的结果。
- 每个 case 的通过/失败、分数、失败检查项和 warning。

## 注意事项

- 评测会调用完整运行时，可能产生真实 LLM 成本和数据库/向量库访问。
- 如果不希望主 Agent 同时写 `agents/logs/run_metrics.jsonl`，可使用 `--disable-agent-metrics`。
- 终端中部分中文可能因编码显示为乱码，建议用 UTF-8 编辑器查看 JSONL 和 Markdown。
