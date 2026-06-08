import os
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import psycopg2
import pandas as pd  # 💡 引入 Pandas 核心
from psycopg2.extras import RealDictCursor
from pydantic import BaseModel, Field
from typing import List, Literal, Optional, Dict, Any
from sentence_transformers import SentenceTransformer
from langchain_deepseek import ChatDeepSeek
from config.settings import DB_PARAMS, POSTGRES_TABLE, BGE_MODEL_PATH
try:
    from search_agent.entity_index import resolve_entity_ids
except Exception:
    try:
        from .entity_index import resolve_entity_ids
    except Exception:
        def resolve_entity_ids(terms, entity_types=None):
            return []
# =====================================================================
# 1. 资产全局配置与本地模型单例加载 (防止多 Agent 实例化时重复加载)
# =====================================================================

TABLE_NAME = POSTGRES_TABLE


print(f"正在初始化 SteamReviewSearchAgent 底层 BGE 模型 (路径: {BGE_MODEL_PATH})...")
try:
    _bge_model = SentenceTransformer(BGE_MODEL_PATH)
    print(" BGE 本地模型单例加载成功！将使用本地算力进行向量化。")
except Exception as e:
    print(f"❌ BGE 模型加载失败，请检查路径: {e}")
    _bge_model = None


# =====================================================================
# 2. 协议层：对外契约 (Pydantic Schema)
# =====================================================================
class SteamReviewSearchSchema(BaseModel):
    vector_search_text: Optional[str] = Field(None, description="用于语义相关性检索的文本（如‘无限流’、‘平衡性’）。")
    min_playtime_minutes: Optional[int] = Field(None, description="过滤最低游玩时长（分钟）。20小时换算为1200。")
    max_playtime_minutes: Optional[int] = Field(None, description="过滤最高游玩时长（分钟）。")
    sentiment_filter: Literal["positive_only", "negative_only", "all"] = Field("all", description="情感过滤器。")
    start_time_days_ago: Optional[int] = Field(None, description="往过去追溯的天数。如‘最近一周’填 7。兼容旧协议。")
    start_date: Optional[str] = Field(None, description="绝对开始日期，格式 YYYY-MM-DD；用于‘2025-04-01之后’或区间起点。")
    end_date: Optional[str] = Field(None, description="绝对结束日期，格式 YYYY-MM-DD；按自然日闭区间处理，即包含当天。")
    start_timestamp: Optional[int] = Field(None, description="Unix 秒级开始时间戳；优先级高于 start_date/start_time_days_ago。")
    end_timestamp: Optional[int] = Field(None, description="Unix 秒级结束时间戳；按半开区间 created_time < end_timestamp 过滤，优先级高于 end_date。")
    time_zone: str = Field("Asia/Shanghai", description="解释 start_date/end_date 的时区，默认 Asia/Shanghai。")
    min_votes_up: Optional[int] = Field(None, description="物理过滤：最低点赞数。")
    min_weighted_score: Optional[float] = Field(None, description="物理过滤：最低官方得分权重。")

    ranking_mode: Literal["single_criterion", "rrf_fusion"] = Field(
        default="single_criterion",
        description="排序决策：single_criterion(单维度) 或 rrf_fusion(多维度复合诉求，启动RRF)。"
    )
    sort_criteria: List[Literal["cosine_similarity", "votes_up", "playtime_forever", "latest_time", "weighted_score"]] = Field(
        default=["cosine_similarity"], description="排序依据项。可多选，多选将触发 RRF 融合。"
    )
    return_fields: List[Literal[
        "id",
        "original_text",
        "enhanced_text",
        "aligned_entity_ids",
        "playtime_forever",
        "votes_up",
        "is_positive",
        "date_formatted",
        "created_time",
        "weighted_score",
    ]] = Field(default=["original_text"], description="指定需要返回的数据库字段。")
    limit: int = Field(default=10000, description="返回的行数上限。默认10000条以保证数据大盘分析的统计学意义，如非明确要求少样本，请勿改小此数值。")
    unsupported_demands: List[str] = Field(default=[], description="拦截不支持的硬性维度（如胜率等）。")
    keyword_terms: List[str] = Field(default=[], description="实体关键词/别名召回词，如 ['门扉', '门扉缔造者']")
    search_mode: Literal["semantic", "keyword", "hybrid", "entity_enhanced"] = Field(
        default="semantic",
        description="semantic=向量检索；keyword=原文关键词召回；hybrid=关键词OR向量召回；entity_enhanced=增强文本 canonical 实体召回"
    )
    keyword_match_fields: List[Literal["original_text", "enhanced_text"]] = Field(
        default_factory=lambda: ["original_text"],
        description="关键词召回实际匹配字段。entity_enhanced 默认只查 enhanced_text。"
    )
    vector_distance_threshold: Optional[float] = Field(
        default=None,
        description="可选向量距离阈值；None 表示不做硬阈值过滤"
    )

# =====================================================================
# 3. 核心 Agent 类封装：一键式数据检索智能体
# =====================================================================
class SteamReviewSearchAgent:
    def __init__(self, temperature: float = 0.0):
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise RuntimeError("请先在环境变量中设置 DEEPSEEK_API_KEY，不要把 API Key 硬编码进代码。")

        self.llm = ChatDeepSeek(
            model="deepseek-chat",                         
            api_key=api_key,
            temperature=temperature                                  
        )
        self.structured_llm = self.llm.with_structured_output(SteamReviewSearchSchema)

    def _extract_parameters(self, agent_request: str) -> SteamReviewSearchSchema:
        system_prompt = (
            "你是一个专业的游戏舆情数据库代理。你的任务是分析其他智能体发来的数据提取请求，"
            f"将其转化为针对 {TABLE_NAME} 表的结构化查询参数。\n\n"
            "【核心防呆拦截准则】:\n"
            "如果请求中包含了当前数据库字段无法支持的硬性过滤、排序维度（如‘胜率’、‘抓取率’等），"
            "你绝对不能将其胡乱映射到现有的物理列上！必须填入 'unsupported_demands' 列表中。\n\n"
            "【时间解析规则】:\n"
            "1. ‘最近N天/最近一周/近30天’优先填 start_time_days_ago。\n"
            "2. ‘YYYY-MM-DD之后/从YYYY-MM-DD开始’填 start_date。\n"
            "3. ‘YYYY-MM-DD之前/截至YYYY-MM-DD’填 end_date。\n"
            "4. ‘A到B之间/公告前后窗口’必须填 start_date 与 end_date。\n"
            "5. 如果请求已经给出 Unix 秒级时间戳，填 start_timestamp/end_timestamp。\n"
            "6. 不要把绝对日期错误转换成 start_time_days_ago。"
        )
        return self.structured_llm.invoke([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": agent_request}
        ])

    def _vectorize_text(self, text: str) -> List[float]:
        if _bge_model is None:
            raise RuntimeError("本地 BGE 模型未正常加载，向量检索不可用！")
        processed_text = f"查询：{text}"
        return _bge_model.encode(processed_text, normalize_embeddings=True).tolist()

    def _get_zoneinfo(self, time_zone: str) -> ZoneInfo:
        """安全获取时区；非法时区回退到 UTC。"""
        try:
            return ZoneInfo(time_zone or "Asia/Shanghai")
        except Exception:
            return ZoneInfo("UTC")

    def _parse_datetime_to_timestamp(self, value: Optional[str], *, is_end: bool, time_zone: str) -> Optional[int]:
        """
        将 YYYY-MM-DD / YYYY-MM-DD HH:MM:SS 等日期文本转换为 Unix 秒级时间戳。
        - 对 date-only 的 end_date 使用“次日 00:00”作为半开区间右边界，确保包含 end_date 当天。
        - 对 datetime 精确到秒的字符串直接使用该时刻。
        """
        if value is None:
            return None
        value = str(value).strip()
        if not value:
            return None
        if value.isdigit():
            return int(value)

        zone = self._get_zoneinfo(time_zone)
        normalized = value.replace("/", "-").replace(".", "-")
        formats = [
            "%Y-%m-%d",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d %H:%M",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%dT%H:%M",
        ]

        parsed = None
        matched_format = None
        for fmt in formats:
            try:
                parsed = datetime.strptime(normalized, fmt)
                matched_format = fmt
                break
            except ValueError:
                continue

        if parsed is None:
            raise ValueError(f"无法解析日期时间: {value}，请使用 YYYY-MM-DD 或 YYYY-MM-DD HH:MM:SS")

        if matched_format == "%Y-%m-%d":
            parsed = datetime(parsed.year, parsed.month, parsed.day, tzinfo=zone)
            if is_end:
                parsed = parsed + timedelta(days=1)
        else:
            parsed = parsed.replace(tzinfo=zone)

        return int(parsed.timestamp())

    def _build_time_filter(self, schema: SteamReviewSearchSchema) -> tuple[List[str], Dict[str, Any], Dict[str, Any]]:
        """生成 created_time 的 SQL 条件、参数与可追踪元数据。"""
        clauses: List[str] = []
        params: Dict[str, Any] = {}
        meta: Dict[str, Any] = {
            "time_zone": schema.time_zone,
            "source": "none",
            "start_timestamp": None,
            "end_timestamp": None,
        }

        start_ts = schema.start_timestamp
        end_ts = schema.end_timestamp

        if start_ts is None and schema.start_date:
            start_ts = self._parse_datetime_to_timestamp(schema.start_date, is_end=False, time_zone=schema.time_zone)
            meta["source"] = "start_date"
        if end_ts is None and schema.end_date:
            end_ts = self._parse_datetime_to_timestamp(schema.end_date, is_end=True, time_zone=schema.time_zone)
            meta["source"] = "end_date" if meta["source"] == "none" else "date_range"

        # 旧协议兼容：仅当没有显式绝对时间/时间戳时，才使用最近 N 天。
        if start_ts is None and end_ts is None and schema.start_time_days_ago is not None:
            current_ts = int(time.time())
            start_ts = current_ts - schema.start_time_days_ago * 86400
            meta["source"] = "recent_days"

        if start_ts is not None:
            clauses.append("created_time >= %(start_timestamp)s")
            params["start_timestamp"] = int(start_ts)
            meta["start_timestamp"] = int(start_ts)
        if end_ts is not None:
            clauses.append("created_time < %(end_timestamp)s")
            params["end_timestamp"] = int(end_ts)
            meta["end_timestamp"] = int(end_ts)

        return clauses, params, meta

    def _apply_schema_overrides(self, schema: SteamReviewSearchSchema, overrides: Optional[Dict[str, Any]]) -> SteamReviewSearchSchema:
        """将上游工具传入的强结构化参数覆盖 LLM 抽取结果，避免时间条件被自然语言误解析。"""
        if not overrides:
            return schema
        payload = schema.dict()
        for key, value in overrides.items():
            if key in payload:
                payload[key] = value
        return SteamReviewSearchSchema(**payload)


    def _execute_physical_search(self, schema: SteamReviewSearchSchema) -> pd.DataFrame:
        """【内部节点 2】物理数据库查询"""
        system_warning = None
        if schema.unsupported_demands:
            system_warning = f"【系统提示】底层数据库暂不支持过滤/排序维度: {schema.unsupported_demands}，已为您最大化匹配已知物理列。"

        # 参数化 WHERE 动态拼接
        where_clauses = ["1=1"]
        sql_params = {}
        entity_id_search_debug = {
            "search_mode": schema.search_mode,
            "keyword_terms": list(schema.keyword_terms or []),
            "resolved_entity_ids": [],
            "used_aligned_entity_ids_filter": False,
            "fallback_to_enhanced_text": False,
            "entity_enhanced_backend": None,
            "fallback_policy": "disabled_by_default; set STS2_ALLOW_ENTITY_ENHANCED_TEXT_FALLBACK=1 to allow legacy fallback",
        }
        
        if schema.keyword_terms:
            keyword_subclauses = []

            if schema.search_mode == "entity_enhanced":
                # Fast path: canonical entity terms -> local entity ids -> PostgreSQL integer[] GIN filter.
                entity_ids = resolve_entity_ids(list(schema.keyword_terms or []))
                entity_id_search_debug["resolved_entity_ids"] = list(entity_ids or [])
                if entity_ids:
                    where_clauses.append("aligned_entity_ids && %(aligned_entity_ids)s::integer[]")
                    sql_params["aligned_entity_ids"] = entity_ids
                    entity_id_search_debug["used_aligned_entity_ids_filter"] = True
                    entity_id_search_debug["entity_enhanced_backend"] = "aligned_entity_ids_gin"
                    print(
                        f"   [SQL Entity-ID-filter] mode=entity_enhanced, "
                        f"terms={schema.keyword_terms}, entity_ids={entity_ids}"
                    )
                else:
                    allow_legacy_fallback = os.getenv("STS2_ALLOW_ENTITY_ENHANCED_TEXT_FALLBACK", "0") == "1"
                    entity_id_search_debug["entity_enhanced_backend"] = (
                        "enhanced_text_fallback" if allow_legacy_fallback else "no_entity_ids_no_fallback"
                    )
                    if allow_legacy_fallback:
                        for i, term in enumerate(schema.keyword_terms):
                            term = str(term).strip()
                            if not term:
                                continue
                            key = f"keyword_{i}"
                            keyword_subclauses.append("(COALESCE(enhanced_text, '') ILIKE %(" + key + ")s)")
                            sql_params[key] = f"%{term}%"
                        if keyword_subclauses:
                            where_clauses.append("(" + " OR ".join(keyword_subclauses) + ")")
                        entity_id_search_debug["fallback_to_enhanced_text"] = True
                        print(
                            f"   [SQL Entity-ID-filter fallback] no ids for terms={schema.keyword_terms}; "
                            f"fallback to enhanced_text ILIKE because STS2_ALLOW_ENTITY_ENHANCED_TEXT_FALLBACK=1."
                        )
                    else:
                        # Fail closed. This prevents silently reporting enhanced_text results as if they came from precomputed IDs.
                        where_clauses.append("FALSE")
                        print(
                            f"   [SQL Entity-ID-filter ERROR] no entity ids for terms={schema.keyword_terms}; "
                            "legacy enhanced_text fallback is disabled. Returning empty set with debug."
                        )
            else:
                match_fields = list(schema.keyword_match_fields or ["original_text"])
                allowed_match_fields = {"original_text", "enhanced_text"}
                match_fields = [f for f in match_fields if f in allowed_match_fields] or ["original_text"]

                for i, term in enumerate(schema.keyword_terms):
                    term = str(term).strip()
                    if not term:
                        continue
                    key = f"keyword_{i}"
                    field_clauses = [
                        f"COALESCE({field}, '') ILIKE %({key})s"
                        for field in match_fields
                    ]
                    keyword_subclauses.append("(" + " OR ".join(field_clauses) + ")")
                    sql_params[key] = f"%{term}%"

                if keyword_subclauses:
                    where_clauses.append("(" + " OR ".join(keyword_subclauses) + ")")
                    print(
                        f"   [SQL Keyword-filter] mode={schema.search_mode}, "
                        f"fields={match_fields}, terms={schema.keyword_terms}"
                    )

        if schema.vector_search_text:
            vector_data = self._vectorize_text(schema.vector_search_text)
            sql_params["embedding_vec"] = f"[{','.join(map(str, vector_data))}]"

            if schema.search_mode == "semantic" and schema.vector_distance_threshold is not None:
                where_clauses.append("embedding <=> %(embedding_vec)s < %(vector_threshold)s")
                sql_params["vector_threshold"] = schema.vector_distance_threshold
                print(f"   [SQL Vector-filter] 距离阈值: {schema.vector_distance_threshold}")

            elif schema.search_mode == "hybrid" and schema.vector_distance_threshold is not None:
                where_clauses.append("embedding <=> %(embedding_vec)s < %(vector_threshold)s")
                sql_params["vector_threshold"] = schema.vector_distance_threshold
        
        effective_sort_criteria = list(schema.sort_criteria or [])

        if not schema.vector_search_text:
            effective_sort_criteria = [c for c in effective_sort_criteria if c != "cosine_similarity"]
            if not effective_sort_criteria:
                effective_sort_criteria = ["latest_time"]

        if schema.min_playtime_minutes is not None:
            where_clauses.append("playtime_forever >= %(min_playtime)s")
            sql_params["min_playtime"] = schema.min_playtime_minutes
        if schema.max_playtime_minutes is not None:
            where_clauses.append("playtime_forever <= %(max_playtime)s")
            sql_params["max_playtime"] = schema.max_playtime_minutes
            
        if schema.sentiment_filter == "positive_only":
            where_clauses.append("is_positive = TRUE")
        elif schema.sentiment_filter == "negative_only":
            where_clauses.append("is_positive = FALSE")
            
        time_clauses, time_params, time_filter_meta = self._build_time_filter(schema)
        where_clauses.extend(time_clauses)
        sql_params.update(time_params)
            
        if schema.min_votes_up is not None:
            where_clauses.append("votes_up >= %(min_votes)s")
            sql_params["min_votes"] = schema.min_votes_up
        if schema.min_weighted_score is not None:
            where_clauses.append("weighted_score >= %(min_score)s")
            sql_params["min_score"] = schema.min_weighted_score
            
        where_statement = " AND ".join(where_clauses)

        query_fields = list(schema.return_fields)
        if "id" not in query_fields:
            query_fields.insert(0, "id")
        
        for mandatory_field in ["aligned_entity_ids", "is_positive", "playtime_forever", "votes_up", "created_time", "date_formatted"]:
            if mandatory_field not in query_fields:
                query_fields.append(mandatory_field)
                
        select_statement = ", ".join(query_fields)
        internal_limit = schema.limit * 2 if schema.ranking_mode == "rrf_fusion" else schema.limit

        # ============================================================
        # Keyword 模式排序保护：
        # - keyword 模式通常不需要 vector_search_text
        # - 没有 vector_search_text 时，不能用 cosine_similarity 排序
        # - 如果剔除后没有排序字段，则默认按 latest_time 排序
        # ============================================================
        effective_sort_criteria = list(schema.sort_criteria or [])

        if schema.search_mode in {"keyword", "entity_enhanced"} or not schema.vector_search_text:
            effective_sort_criteria = [
                c for c in effective_sort_criteria
                if c != "cosine_similarity"
            ]

        if not effective_sort_criteria:
            effective_sort_criteria = ["latest_time"]

        effective_ranking_mode = schema.ranking_mode
        if len(effective_sort_criteria) <= 1:
            effective_ranking_mode = "single_criterion"

        print(
            f"   [SQL Sort] search_mode={schema.search_mode}, "
            f"vector_enabled={bool(schema.vector_search_text)}, "
            f"effective_sort_criteria={effective_sort_criteria}"
        )

        rank_lists = {}
        
        try:
            conn = psycopg2.connect(**DB_PARAMS)
            cur = conn.cursor(cursor_factory=RealDictCursor)
            
            for criterion in effective_sort_criteria:
                base_sql = f"SELECT {select_statement} FROM {TABLE_NAME} WHERE {where_statement} "
                
                if criterion == "cosine_similarity":
                    if not schema.vector_search_text: continue
                    # 💡 直接复用在 WHERE 阶段就算好的向量参数，进行排序
                    base_sql += "ORDER BY embedding <=> %(embedding_vec)s ASC "
                    
                elif criterion == "votes_up":
                    base_sql += "ORDER BY votes_up DESC "
                elif criterion == "playtime_forever":
                    base_sql += "ORDER BY playtime_forever DESC "
                elif criterion == "latest_time":
                    base_sql += "ORDER BY created_time DESC "
                elif criterion == "weighted_score":
                    base_sql += "ORDER BY weighted_score DESC "
                    
                base_sql += f"LIMIT {internal_limit};"
                cur.execute(base_sql, sql_params)
                rank_lists[criterion] = cur.fetchall()
                
            cur.close()
            conn.close()
            
        except Exception as e:
            err_df = pd.DataFrame(columns=query_fields)
            err_df.attrs = {"search_status": "database_error", "system_warning": f"物理异常: {str(e)}", "data_count": 0, "time_filter": time_filter_meta, "entity_id_search_debug": entity_id_search_debug}
            return err_df

        if not rank_lists:
            empty_df = pd.DataFrame(columns=query_fields)
            empty_df.attrs = {"search_status": "no_results_found", "system_warning": system_warning, "data_count": 0, "time_filter": time_filter_meta, "entity_id_search_debug": entity_id_search_debug}
            return empty_df
            
        final_docs = []
        if effective_ranking_mode == "single_criterion" or len(rank_lists) == 1:
            first_list = list(rank_lists.values())[0]
            final_docs = first_list[:schema.limit]
        else:
            rrf_scores = {}
            doc_details = {}
            k = 60
            for criterion, doc_list in rank_lists.items():
                for rank, doc in enumerate(doc_list):
                    doc_id = doc["id"]
                    doc_details[doc_id] = doc 
                    if doc_id not in rrf_scores: rrf_scores[doc_id] = 0.0
                    rrf_scores[doc_id] += 1.0 / (k + (rank + 1))
            sorted_rrf = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
            final_docs = [doc_details[doc_id] for doc_id, _ in sorted_rrf[:schema.limit]]

        df = pd.DataFrame(final_docs)
        if df.empty:
            df = pd.DataFrame(columns=query_fields)
            
        df.attrs = {
            "search_status": "success_best_effort" if system_warning else "success",
            "system_warning": system_warning,
            "data_count": len(df),
            "time_filter": time_filter_meta,
            "entity_id_search_debug": entity_id_search_debug,
        }
        return df

    def run(self, natural_language_request: str, schema_overrides: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
        """
        对外暴露的核心网关。

        schema_overrides 用于让上游工具以结构化方式覆盖 LLM 解析结果，
        典型用途是传入 start_date/end_date/start_timestamp/end_timestamp，避免时间条件被自然语言误解析。
        """
        print(f"\n[Agent 启动] 收到检索派发请求: \"{natural_language_request}\"")
        parsed_meta = self._extract_parameters(natural_language_request)
        parsed_meta = self._apply_schema_overrides(parsed_meta, schema_overrides)
        
        if parsed_meta.unsupported_demands:
            print(f"\033[93m⚠️ [检测到数据库盲区字段]: {parsed_meta.unsupported_demands}，启动尽力而为防御机制。\033[0m")
        if schema_overrides:
            print(f"   [Schema Override] 已应用上游强结构化覆盖参数: {schema_overrides}")
        
        df_response = self._execute_physical_search(parsed_meta)
        
        # 🚨 致命修复：绝不姑息底层报错，直接在控制台亮红灯！
        if df_response.attrs.get('search_status') == 'database_error':
            print(f"\n\033[91m❌ [数据库底层抛错] 拦截到严重物理崩溃: {df_response.attrs.get('system_warning')}\033[0m\n")
            
        print(f"[Agent 结束] 检索流完成，成功抽取 {df_response.attrs.get('data_count', 0)} 条最相关 DataFrame 行数据。")
        return df_response