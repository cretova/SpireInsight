# STS2 舆情分析项目 v02

这是一个面向《杀戮尖塔 2》的 Steam 舆情分析 Agent 项目。系统围绕玩家评论、公告知识库、实体索引、Neo4j 图谱和本地向量模型，回答实体风评、热点发现、实体关系、版本影响和整体趋势等问题。

项目的核心入口是 `run_pipeline.py`。外部调用时应优先调用 `main_agent.run(question)` 或使用 `run_pipeline.ask(...)`，不要直接调用底层 `AnalyzeAgent`。

## 项目结构

```text
v02/
  run_pipeline.py              # 本地 CLI 入口和运行时构建器
  .env                         # 本地环境变量，包含 API key 和数据库密码
  agents/                      # Agent 主系统：调度、检索、分析、指标、审计日志
  config/                      # 项目配置入口
  data/                        # Steam 评论数据和同步脚本
  eval/                        # 基准评测集、评测 runner 和评测结果
  model/                       # 本地 embedding/NER 模型和种子数据
  logs/                        # 根级短期/长期会话记忆
```

## 核心链路

```text
用户问题
  -> run_pipeline.py
    -> main_agent：请求解释、任务拆分、意图识别、工具链规划、反思
      -> analyze_agent：实体风评、关系、版本影响、趋势、证据审查
        -> search_agent：Steam 评论检索、实体索引、公告知识库检索
      -> metrics：运行指标、工具准确率、成本耗时、证据状态
      -> logs：审计日志、反思日志、LLM 用量和 run metrics
```

## 目录说明

- [agents/README.md](agents/README.md)：Agent 系统总览。
- [eval/README.md](eval/README.md)：评测用例、评测 runner、评分规则和结果输出。
- [data/README.md](data/README.md)：Steam 评论 CSV、增量抓取和 pgvector 同步。
- [config/README.md](config/README.md)：`.env`、PostgreSQL、Neo4j、Dify 和本地模型路径配置。
- [model/README.md](model/README.md)：本地模型、实体别名种子和 intent 种子数据。

## 主要能力

- `Discovery_Probe`：发现近期玩家热点、候选实体和可追问方向。
- `Entity_Opinion`：分析某个实体的玩家风评、情感切片、主题和高热评论。
- `Entity_Relation`：分析实体共现、PMI、图谱关系和条件伴随线索。
- `Version_Impact`：分析版本、公告或补丁前后的评论变化。
- `Overall_Trend`：分析整体评论量、好评率和时间窗口趋势。
- `Player_Segment`：按游玩时长、推荐状态等玩家群体切片。

## 环境配置

项目会从根目录 `.env` 读取配置。最小配置通常需要：

```dotenv
DEEPSEEK_API_KEY=your_deepseek_key

POSTGRES_DB=sts2_steam_review_zhs
POSTGRES_USER=postgres
POSTGRES_PASSWORD=your_password
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_TABLE=sts2_comments

NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password
NEO4J_DATABASE=neo4j

DIFY_API_BASE_URL=https://api.dify.ai/v1
DIFY_API_KEY=your_dify_key
DIFY_DATASET_ID=your_dataset_id

MODEL_ROOT=model
BGE_MODEL_PATH=model/bge_local
NER_MODEL_PATH=model/bert_new
KNN_SEED_DATA_PATH=model/knn_seed_data.json
```

`config/settings.py` 会加载 `.env` 并提供默认路径。`.env` 中包含密钥和密码，不应提交或分享。

## 数据准备

初始化 Steam 评论 CSV：

```powershell
python data\steam_review\update_steam_reviews.py init-csv
```

增量更新最近评论：

```powershell
python data\steam_review\update_steam_reviews.py update
```

回填历史评论：

```powershell
python data\steam_review\update_steam_reviews.py backfill --stop-date 2025-01-01 --max-pages 300
```

同步到 pgvector：

```powershell
python data\steam_review\pgvector_sync.py
```

刷新已有 embedding 和实体对齐：

```powershell
python data\steam_review\pgvector_sync.py --refresh-existing
```

## 运行项目

直接传入问题：

```powershell
python run_pipeline.py "静默猎手风评如何？"
```

不传问题时进入交互输入：

```powershell
python run_pipeline.py
```

本地调试时禁用 Neo4j：

```powershell
python run_pipeline.py --no-neo4j "最近整体风评如何？"
```

Python 代码中复用运行时：

```python
from run_pipeline import ask

answer = ask("门扉和静默猎手有什么关系？")
print(answer)
```

## 评测

运行全部 benchmark cases：

```powershell
python eval\eval_runner.py
```

只跑前 N 条：

```powershell
python eval\eval_runner.py --limit 3
```

按 case 或 category 筛选：

```powershell
python eval\eval_runner.py --case-id entity_opinion_001
python eval\eval_runner.py --category entity_opinion
```

评测结果会写入：

- `eval/results/eval_results_latest.json`
- `eval/results/eval_results_latest.md`
- `eval/results/eval_results_YYYYMMDD_HHMMSS.json`
- `eval/results/eval_results_YYYYMMDD_HHMMSS.md`

## 日志和指标

主要运行产物位于 `agents/logs/`：

- `audit_log_*.json` / `.txt`：每轮分析步骤的审计日志。
- `main_agent_reflection_log.jsonl`：主 Agent 反思记录。
- `run_metrics.jsonl`：每轮请求的结构化指标汇总。
- `run_metrics/`：按 run id 保存的单次指标 JSON。
- `llm_usage/llm_usage.jsonl`：LLM 调用用量记录。

根目录 `logs/` 主要保存会话记忆：

- `main_agent_memory.jsonl`
- `short_conversation_memory.json`

## 证据边界

系统默认采用证据优先的回答策略：

- 评论共现、PMI 和 Neo4j 路径只能说明关系线索，不能直接证明因果。
- 版本影响类问题需要公告窗口、整体基线和 evidence judge 共同约束。
- 样本不足、无数据或实体解析不确定时，应降级表达、拒绝强结论或请求澄清。
- Discovery 类任务只做候选发现，不自动等同于完整风评分析。

## 维护提示

- 修改实体别名时，优先检查 `model/knn_seed_data.json` 和 `agents/search_agent/sts2_entity_index.csv` 是否一致。
- 修改 intent 行为时，检查 `model/intent_seed_data.json`、`agents/main_agent/main_agent_skill.md` 和评测用例。
- 修改数据字段或 pgvector 表结构时，同步更新 `data/steam_review/pgvector_sync.py` 和 `search_agent` 检索逻辑。
- 修改工具链或证据规则后，建议运行 `eval/eval_runner.py` 做回归评测。
