# config 目录说明

`config` 保存项目级配置入口。目前主要文件是 `settings.py`，负责从项目根目录 `.env` 和系统环境变量中读取 API、数据库、知识库、图谱和本地模型路径配置。

## 主要文件

### `settings.py`

主要职责：

- 定位项目根目录 `PROJECT_ROOT`。
- 加载 `v02/.env`。
- 读取 DeepSeek、Dify、PostgreSQL、Neo4j 和本地模型路径配置。
- 提供 `DB_PARAMS` 等公共配置对象给其他模块复用。

主要变量：

- `PROJECT_ROOT`：项目根目录。
- `DEEPSEEK_API_KEY`：DeepSeek API key。
- `DIFY_API_BASE_URL`：Dify API base URL，默认 `https://api.dify.ai/v1`。
- `DIFY_API_KEY`：Dify API key。
- `DIFY_DATASET_ID`：Dify 知识库 dataset id。
- `POSTGRES_DB`：PostgreSQL 数据库名，默认 `sts2_steam_review_zhs`。
- `POSTGRES_USER`：PostgreSQL 用户名，默认 `postgres`。
- `POSTGRES_PASSWORD`：PostgreSQL 密码。
- `POSTGRES_HOST`：PostgreSQL host，默认 `localhost`。
- `POSTGRES_PORT`：PostgreSQL port，默认 `5432`。
- `POSTGRES_TABLE`：评论表名，默认 `sts2_comments`。
- `DB_PARAMS`：psycopg2 可用的数据库连接参数字典。
- `NEO4J_URI`：Neo4j bolt 地址，默认 `bolt://localhost:7687`。
- `NEO4J_USER`：Neo4j 用户名。
- `NEO4J_PASSWORD`：Neo4j 密码。
- `NEO4J_DATABASE`：Neo4j database。
- `MODEL_ROOT`：本地模型根目录，默认 `model`。
- `BGE_MODEL_PATH`：向量模型路径，默认 `model/bge_local`。
- `NER_MODEL_PATH`：NER/实体模型路径，默认 `model/bert_new`。
- `KNN_SEED_DATA_PATH`：实体别名 KNN 种子数据路径，默认 `model/knn_seed_data.json`。

辅助函数：

- `require_env(name, value)`：检查必填环境变量；为空时抛出 `RuntimeError`。

## 推荐 `.env` 示例

```dotenv
DEEPSEEK_API_KEY=your_deepseek_key

DIFY_API_BASE_URL=https://api.dify.ai/v1
DIFY_API_KEY=your_dify_key
DIFY_DATASET_ID=your_dataset_id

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

MODEL_ROOT=model
BGE_MODEL_PATH=model/bge_local
NER_MODEL_PATH=model/bert_new
KNN_SEED_DATA_PATH=model/knn_seed_data.json
```

## 被哪些模块使用

- `search_agent`：读取 PostgreSQL/pgvector 和 Dify 知识库配置。
- `analyze_agent`：读取 Neo4j、本地模型和 LLM 相关配置。
- `data/steam_review/pgvector_sync.py`：可读取 `.env` 中的数据库配置。
- `main_agent` 和评测脚本：运行时依赖这些环境变量完成完整链路。

## 注意事项

- `.env` 不应提交或分享，里面可能包含 API key 和数据库密码。
- `settings.py` 中多数值有默认值，但 key、密码、dataset id 通常需要手动配置。
- PowerShell 预览中文注释时可能乱码，不影响 Python 读取配置。
