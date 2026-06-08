import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 加载项目根目录 .env
load_dotenv(PROJECT_ROOT / ".env")


def require_env(name: str, value: str | None):
    if not value:
        raise RuntimeError(f"缺少环境变量 {name}，请在 .env 中配置。")
    return value


# DeepSeek
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

# Dify
DIFY_API_BASE_URL = os.getenv("DIFY_API_BASE_URL", "https://api.dify.ai/v1")
DIFY_API_KEY = os.getenv("DIFY_API_KEY")
DIFY_DATASET_ID = os.getenv("DIFY_DATASET_ID")

# PostgreSQL / pgvector
POSTGRES_DB = os.getenv("POSTGRES_DB", "sts2_steam_review_zhs")
POSTGRES_USER = os.getenv("POSTGRES_USER", "postgres")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "")
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5432")
POSTGRES_TABLE = os.getenv("POSTGRES_TABLE", "sts2_comments")

DB_PARAMS = {
    "dbname": POSTGRES_DB,
    "user": POSTGRES_USER,
    "password": POSTGRES_PASSWORD,
    "host": POSTGRES_HOST,
    "port": POSTGRES_PORT,
}

# Neo4j
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "")

# Local models
MODEL_ROOT = Path(os.getenv("MODEL_ROOT", str(PROJECT_ROOT / "model")))
BGE_MODEL_PATH = os.getenv("BGE_MODEL_PATH", str(MODEL_ROOT / "bge_local"))
NER_MODEL_PATH = os.getenv("NER_MODEL_PATH", str(MODEL_ROOT / "bert_new"))
KNN_SEED_DATA_PATH = os.getenv("KNN_SEED_DATA_PATH", str(MODEL_ROOT / "knn_seed_data.json"))