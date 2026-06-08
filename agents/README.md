# agents 总目录说明

`agents` 是《杀戮尖塔 2》舆情分析项目的 Agent 系统目录，包含主调度、数据检索、深度分析、审计日志和运行指标等模块。整体设计是分层协作：`main_agent` 负责理解问题和规划工具链，`search_agent` 负责检索 Steam 评论和公告知识库，`analyze_agent` 负责执行具体分析，`metrics` 负责指标采集，`logs` 保存运行证据与审计结果。

## 总体架构

```text
用户问题
  -> main_agent
     -> 请求解释 / 任务拆分 / 意图识别 / 工具链规划 / 反思
       -> analyze_agent
          -> player_profile / EP / EE / EA / PP / baseline_trend / evidence_judge
            -> search_agent
               -> Steam 评论检索 / 实体索引 / 公告知识库检索
       -> metrics
          -> 运行指标 / 工具准确率 / 证据审查 / 成本耗时
       -> logs
          -> 审计日志 / 反思日志 / LLM 用量 / run metrics
```

## 子目录概览

### `main_agent/`

主调度层，负责把用户自然语言请求变成可执行的分析计划。

主要能力：

- 解释用户请求并拆分原子任务。
- 识别 intent，例如实体风评、实体关系、版本影响、整体趋势、热点发现等。
- 根据 policy 限制每类任务可调用的工具。
- 调用 `AnalyzeAgent` 执行计划。
- 对结果进行反思，决定是否补证据、重规划、澄清或终止。
- 保存短期会话记忆和反思记录。

关键文件包括 `main_agent.py`、`intent_router.py`、`entity_alignment_tool.py`、`memory_store.py`。

详细说明见：[main_agent/READMD.md](main_agent/READMD.md)

### `analyze_agent/`

深度分析执行层，负责运行具体分析工具并产出证据包。

主要能力：

- 生成玩家画像和评论母板。
- 分析实体风评、情感切片、主题和高热评论。
- 分析实体共现、PMI、图谱关系和条件伴随关系。
- 分析公告/版本更新前后的评论窗口变化。
- 计算整体趋势或实体趋势对照。
- 执行证据审查，限制无证据强结论和强因果表述。

关键文件包括 `analyze_agent.py`、`player_profile.py`、`ep_tool_aligned.py`、`ee_tool_aligned.py`、`ea_tool.py`、`baseline_trend_tool.py`、`evidence_judge_tool.py`、`check_agent_aligned.py`。

详细说明见：[analyze_agent/READMD.md](analyze_agent/READMD.md)

### `search_agent/`

数据检索层，负责提供 Steam 评论、实体索引和公告知识库证据。

主要能力：

- 将自然语言检索需求解析为结构化评论检索参数。
- 按时间、推荐状态、游玩时长、关键词、实体 ID 等条件检索评论。
- 加载 `sts2_entity_index.csv`，支持实体名、别名和 ID 转换。
- 从 Dify 知识库检索公告、更新日志和版本说明片段。

关键文件包括 `steam_search_agent.py`、`entity_index.py`、`search_kb.py`、`sts2_entity_index.csv`。

详细说明见：[search_agent/READMD.md](search_agent/READMD.md)

### `metrics/`

指标采集层，负责把一次运行过程转成结构化评估数据。

主要能力：

- 记录端到端状态、intent、最终状态和错误类型。
- 统计延迟、步骤数、工具调用数、重试数和反思状态。
- 统计 expected tool 与 actual tool 的匹配率。
- 汇总 evidence judge 结果、无数据处理、低样本检测和因果风险。
- 记录 LLM token、调用次数和估算成本。

关键文件包括 `run_metrics_schema.py`、`metrics_collector.py`、`metrics_writer.py`、`llm_usage_tracker.py`。

详细说明见：[metrics/READMD.md](metrics/READMD.md)

### `logs/`

运行产物目录，保存审计日志、反思日志、运行指标和 LLM 用量记录。

主要内容：

- `audit_log_*.json`：结构化审计日志。
- `audit_log_*.txt`：人类可读审计日志。
- `main_agent_reflection_log.jsonl`：主 Agent 反思记录。
- `run_metrics.jsonl`：所有 run 的指标汇总。
- `run_metrics/`：按 run id 保存的单次指标 JSON。
- `llm_usage/llm_usage.jsonl`：LLM 调用用量记录。

详细说明见：[logs/READMD.md](logs/READMD.md)

## 典型运行链路

1. 用户提出舆情分析问题。
2. `main_agent` 解释请求、拆分任务并识别 intent。
3. `main_agent` 根据 intent policy 生成结构化执行计划。
4. `analyze_agent` 按计划调用玩家画像、EP、EE、EA、趋势或证据审查工具。
5. `search_agent` 为分析工具提供 Steam 评论样本、实体映射和公告知识库片段。
6. `CheckAgent` 对步骤输出进行审计，并写入 `logs/audit_log_*`。
7. `main_agent` 对分析结果进行反思，必要时补证据。
8. `metrics` 汇总本轮运行指标，写入 `logs/run_metrics.jsonl` 和 `logs/run_metrics/`。
9. `main_agent` 生成最终回答。

## 主要分析类型

- `Discovery_Probe`：无明确实体的热点、候选实体或主题发现。
- `Entity_Opinion`：某个卡牌、角色、机制、Boss 等实体的玩家风评分析。
- `Entity_Relation`：两个实体之间或某范围内实体对之间的共现、关系和图谱线索。
- `Version_Impact`：版本、公告、补丁前后对评论趋势或实体风评的影响分析。
- `Overall_Trend`：整体好评率、负评率、评论量和时间窗口趋势分析。
- `Player_Segment`：按游玩时长、推荐状态等切分玩家群体。

## 证据边界

系统当前强调“证据先行”：

- 评论共现、PMI 和 Neo4j 路径只能说明关系线索，不能直接证明因果。
- 版本影响问题默认因果风险较高，需要公告窗口、整体基线和 evidence judge 共同约束。
- 样本不足、无数据或实体解析不确定时，应降级表达或请求澄清。
- Discovery 只返回候选发现和可追问方向，不等同于完整风评结论。

## 文件命名说明

各子目录目前使用的是 `READMD.md`，这是按当前项目已有请求创建的说明文件名；本总说明使用标准文件名 `README.md`，作为 `agents` 目录入口。
