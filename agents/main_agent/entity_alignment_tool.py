import os
import sys

print(
    "[DEBUG EntityAlignmentTool import]",
    "pid=", os.getpid(),
    "module=", __name__,
    "file=", __file__,
)
import re
import json
import difflib
import torch
import numpy as np
from collections import Counter
from sklearn.neighbors import NearestNeighbors
from transformers import AutoTokenizer, AutoModelForTokenClassification, AutoModel, pipeline



# ==========================================
# 1. 全局环境与路径配置 (动态相对路径)
# ==========================================
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

# 获取当前脚本文件所在的绝对目录 (即 sts2_project/agents/main_agent/)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# 向上退两层找到项目根目录 (main_agent -> agents -> sts2_project)
# 注意：如果你的 main_agent 不是文件夹，而是直接放在 agents 目录下，这里只需保留一个 ".."
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))

# 动态拼接 model 文件夹下的路径
NER_MODEL_PATH = os.path.join(PROJECT_ROOT, "model", "bert_new")
EMBED_MODEL_PATH = os.path.join(PROJECT_ROOT, "model", "bge_local")
SEED_DATA_PATH = os.path.join(PROJECT_ROOT, "model", "knn_seed_data.json")

device_id = 0 if torch.cuda.is_available() else -1
device_str = "cuda:0" if torch.cuda.is_available() else "cpu"

MAX_NER_CHARS = int(os.getenv("ENTITY_ALIGNMENT_MAX_NER_CHARS", "320"))
MAX_EMBED_CHARS = int(os.getenv("ENTITY_ALIGNMENT_MAX_EMBED_CHARS", "256"))

def _prepare_text_for_model(text: str, max_chars: int = 320) -> str:
    """
    给本地 BERT/BGE 的安全输入。避免长评论超过 512 token 后触发
    tensor size mismatch。这里先做字符级保守截断，tokenizer 层再做
    truncation=True / max_length=512 双保险。
    """
    text = str(text or "")
    text = re.sub(r"【补充信息：[^】]+】", "", text)
    text = re.sub(r"\s+", "", text).strip()
    if not text:
        return ""
    return text[:max_chars]



# ==========================================
# 2. 动态词源分类器 (核心对齐类)
# ==========================================
class DynamicEntityAligner:
    """双轨制词源分类器，融合字面编辑距离与高维语义空间"""
    def __init__(self, embed_model_path, seed_path, device="cpu"):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(embed_model_path, use_fast=False)
        self.model = AutoModel.from_pretrained(embed_model_path).to(device)
        self.model.eval()
        
        self.variant_words = []
        self.canonical_labels = []
        self.knn = NearestNeighbors(n_neighbors=1, metric='cosine')
        self.is_trained = False
        
        # 自动加载种子数据并训练
        self._load_and_fit(seed_path)

    def _get_embedding(self, text):
        text = _prepare_text_for_model(text, max_chars=256)
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            vec = outputs.last_hidden_state[:, 0]
            vec = torch.nn.functional.normalize(vec, p=2, dim=1)
        return vec.cpu().numpy()[0]

    def _load_and_fit(self, seed_path):
        if not os.path.exists(seed_path):
            print(f"⚠️ 警告: 找不到种子文件 {seed_path}，对齐器将返回原词。")
            return
            
        with open(seed_path, "r", encoding="utf-8") as f:
            seed_data = json.load(f)
            
        embeddings = []
        for item in seed_data:
            canonical = item["canonical_entity"]
            all_words = [canonical] + item["variants"]
            
            for word in all_words:
                self.variant_words.append(word)
                self.canonical_labels.append(canonical)
                embeddings.append(self._get_embedding(word))
                
        if embeddings:
            self.knn.fit(np.array(embeddings))
            self.is_trained = True

    def predict(self, unknown_entity, sem_threshold=0.85, lex_threshold=0.55):
        if not self.is_trained or not unknown_entity:
            return unknown_entity
            
        # 轨道一：字面编辑距离匹配
        best_lex_sim = 0
        best_lex_canonical = None
        
        for i, variant in enumerate(self.variant_words):
            sim = difflib.SequenceMatcher(None, unknown_entity, variant).ratio()
            if sim > best_lex_sim:
                best_lex_sim = sim
                best_lex_canonical = self.canonical_labels[i]
                
        if best_lex_sim >= lex_threshold:
            return best_lex_canonical

        # 轨道二：高维语义匹配
        query_vec = self._get_embedding(unknown_entity).reshape(1, -1)
        distances, indices = self.knn.kneighbors(query_vec)
        similarity = 1 - distances[0][0] 
        best_match_idx = indices[0][0]
        
        if similarity >= sem_threshold:
            return self.canonical_labels[best_match_idx]
            
        # 轨道三：未匹配成功，保持原样
        return unknown_entity


# ==========================================
# 3. 全局模型单例初始化 (防止反复加载)
# ==========================================
print("🧠 [Entity Tool] 正在初始化 NER 提取引擎...")
try:
    ner_tokenizer = AutoTokenizer.from_pretrained(NER_MODEL_PATH)
    ner_model = AutoModelForTokenClassification.from_pretrained(NER_MODEL_PATH)
    # 开启碎片智能聚变
    ner_pipeline = pipeline(
        "ner", 
        model=ner_model, 
        tokenizer=ner_tokenizer, 
        device=device_id,
        aggregation_strategy="simple" 
    )
    print("✅ [Entity Tool] NER 引擎就绪！")
except Exception as e:
    print(f"❌ [Entity Tool] NER 模型加载失败: {e}")
    ner_pipeline = None

print("🧠 [Entity Tool] 正在初始化动态实体对齐引擎...")
try:
    entity_aligner = DynamicEntityAligner(embed_model_path=EMBED_MODEL_PATH, seed_path=SEED_DATA_PATH, device=device_str)
    print("✅ [Entity Tool] 实体对齐引擎就绪！")
except Exception as e:
    print(f"❌ [Entity Tool] 对齐引擎加载失败: {e}")
    entity_aligner = None


# ==========================================
# 4. 对外暴露的核心网关函数
# ==========================================
def _dedupe_keep_order(values):
    """去重但保留出现顺序，避免 set() 打乱实体顺序。"""
    seen = set()
    output = []
    for value in values or []:
        value = str(value or "").strip()
        if not value or value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output


def _scan_seed_variants_in_text(text: str, min_variant_len: int = 2) -> list[dict]:
    """
    保留函数名仅为兼容旧代码；当前不做 seed substring 直扫。

    设计决策：NER 是项目内微调模型，实体提取应以 NER 输出为准；
    seed_data 只用于 DynamicEntityAligner.predict(raw_mention) 的别名/语义归一化，
    不在整句上做 substring scan，避免短别名误触发。
    """
    return []


def _run_ner_extract(clean_text: str, quiet: bool = False) -> list[str]:
    """运行 NER 并返回原始实体片段；异常时返回空列表，不中断主流程。"""
    if not ner_pipeline or not clean_text:
        return []

    extracted_raw_entities = []
    try:
        try:
            predictions = ner_pipeline(clean_text, truncation=True, max_length=512)
        except TypeError:
            predictions = ner_pipeline(clean_text)
        for pred in predictions:
            word = str(pred.get("word", "")).replace(" ", "").strip()
            if word:
                extracted_raw_entities.append(word)
    except Exception as e:
        if not quiet:
            print(f"实体提取时发生异常: {e}")
        return []

    return _dedupe_keep_order(extracted_raw_entities)


def _build_normalized_request(request: str, mappings: list[dict]) -> str:
    """用 canonical_name 替换输入问题中的 raw_mention，生成增强后的问题文本。"""
    normalized = str(request or "")
    for item in sorted(mappings or [], key=lambda x: len(str(x.get("raw_mention", ""))), reverse=True):
        raw = str(item.get("raw_mention", "")).strip()
        canonical = str(item.get("canonical_name", "")).strip()
        if raw and canonical and raw != canonical:
            normalized = normalized.replace(raw, canonical)
    return normalized


def entity_alignment_detail(
    request: str,
    quiet: bool = False,
    max_chars: int = MAX_NER_CHARS,
    sem_threshold: float = 0.85,
    lex_threshold: float = 0.55,
) -> dict:
    """
    实体提取 + 对齐 + 问题增强的详细接口。

    返回字段：
    - canonical_entities: 标准实体列表，供 planner / target_entities 使用；
    - raw_mentions: 用户原始实体说法，供 entity_resolver 追溯；
    - mention_mappings: raw -> canonical 的详细映射；
    - normalized_request: 将已识别别名替换为 canonical 后的问题；
    - status: success / no_entities / alignment_unavailable / empty_input。
    """
    original_text = str(request or "")
    clean_text = _prepare_text_for_model(original_text, max_chars=max_chars)

    if not clean_text:
        return {
            "status": "empty_input",
            "canonical_entities": [],
            "raw_mentions": [],
            "mention_mappings": [],
            "normalized_request": original_text,
            "alignment_available": bool(ner_pipeline and entity_aligner),
        }

    if not entity_aligner:
        if not quiet:
            print("⚠️ 实体对齐模块未正确初始化，跳过实体抓取。")
        return {
            "status": "alignment_unavailable",
            "canonical_entities": [],
            "raw_mentions": [],
            "mention_mappings": [],
            "normalized_request": original_text,
            "alignment_available": False,
        }

    mappings: list[dict] = []

    # 1. 先跑微调 NER：实体边界由 NER 决定。
    # seed_data 不直接扫描整句，只在下一步 DynamicEntityAligner.predict(raw_word) 中
    # 作为别名/语义归一化的候选空间。
    seen_raw = set()
    for raw_word in _run_ner_extract(clean_text, quiet=quiet):
        if raw_word in seen_raw:
            continue
        try:
            canonical_name = entity_aligner.predict(
                raw_word,
                sem_threshold=sem_threshold,
                lex_threshold=lex_threshold,
            )
        except Exception:
            canonical_name = raw_word

        mappings.append({
            "raw_mention": raw_word,
            "canonical_name": canonical_name,
            "match_method": "ner_plus_aligner",
            "confidence": None,
        })
        seen_raw.add(raw_word)

    raw_mentions = _dedupe_keep_order([m.get("raw_mention") for m in mappings])
    canonical_entities = _dedupe_keep_order([m.get("canonical_name") for m in mappings])
    normalized_request = _build_normalized_request(original_text, mappings)

    return {
        "status": "success" if canonical_entities else "no_entities",
        "canonical_entities": canonical_entities,
        "raw_mentions": raw_mentions,
        "mention_mappings": mappings,
        "normalized_request": normalized_request,
        "alignment_available": True,
    }


def enhance_question_entities(
    question: str,
    quiet: bool = False,
    max_chars: int = MAX_NER_CHARS,
) -> dict:
    """单个切分后问题的实体增强接口，供 MainAgent 在 task.question 级别调用。"""
    return entity_alignment_detail(question, quiet=quiet, max_chars=max_chars)


def enhance_questions_entities(
    questions: list[str],
    quiet: bool = False,
    max_chars: int = MAX_NER_CHARS,
) -> list[dict]:
    """批量增强多个切分后的 atomic question。"""
    return [
        entity_alignment_detail(q, quiet=quiet, max_chars=max_chars)
        for q in (questions or [])
    ]


def entity_alignment(request: str, quiet: bool = False, max_chars: int = MAX_NER_CHARS) -> list[str]:
    """
    兼容旧接口：只返回对齐后的标准实体列表。
    新代码建议优先使用 entity_alignment_detail / enhance_question_entities。
    """
    detail = entity_alignment_detail(request, quiet=quiet, max_chars=max_chars)
    return detail.get("canonical_entities", []) or []
