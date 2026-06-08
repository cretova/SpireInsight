import json
from pathlib import Path
from typing import Any, Dict, List

from sklearn.neighbors import NearestNeighbors
from sentence_transformers import SentenceTransformer


class IntentRouter:
    """
    Embedding-KNN open-set intent router.

    It is intentionally used as a semantic checker, not as the only authority.
    MainAgent should merge this result with the LLM request interpreter and policy table.
    """

    def __init__(
        self,
        model_path: str = "model/bge_local",
        seed_path: str = "model/intent_seed_data.json",
        top_k: int = 5,
        min_confidence: float = 0.58,
        min_margin: float = 0.06,
        min_top_similarity: float = 0.52,
        min_label_purity: float = 0.60,
    ):
        self.model_path = model_path
        self.seed_path = seed_path
        self.top_k = top_k
        self.min_confidence = min_confidence
        self.min_margin = min_margin
        self.min_top_similarity = min_top_similarity
        self.min_label_purity = min_label_purity

        self.model = SentenceTransformer(model_path)
        self.seed_data = self._load_seed_data(seed_path)
        self.examples: List[str] = []
        self.labels: List[str] = []

        for item in self.seed_data:
            label = str(item.get("intent_type", "")).strip()
            for text in item.get("examples", []) or []:
                text = str(text or "").strip()
                if label and text:
                    self.examples.append(text)
                    self.labels.append(label)

        if not self.examples:
            raise ValueError(f"IntentRouter seed data is empty: {seed_path}")

        self.embeddings = self.model.encode(
            self.examples,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        self.knn = NearestNeighbors(
            n_neighbors=min(top_k, len(self.examples)),
            metric="cosine",
        )
        self.knn.fit(self.embeddings)

    @staticmethod
    def _load_seed_data(seed_path: str) -> List[Dict[str, Any]]:
        path = Path(seed_path)
        if not path.exists():
            raise FileNotFoundError(f"IntentRouter seed file not found: {seed_path}")
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError("intent_seed_data.json must be a JSON list")
        return data

    def classify(self, query: str) -> Dict[str, Any]:
        query = str(query or "").strip()
        if not query:
            return {
                "route_status": "clarify",
                "intent_type": "need_clarification",
                "raw_intent_type": "",
                "confidence": 0.0,
                "margin": 0.0,
                "top_similarity": 0.0,
                "label_purity": 0.0,
                "low_confidence": True,
                "matched_examples": [],
                "message": "空问题无法分类。",
            }

        query_emb = self.model.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        distances, indices = self.knn.kneighbors(query_emb)
        distances = distances[0]
        indices = indices[0]

        votes: Dict[str, float] = {}
        label_counts: Dict[str, int] = {}
        matched_examples = []

        for dist, idx in zip(distances, indices):
            sim = 1.0 - float(dist)
            label = self.labels[int(idx)]
            votes[label] = votes.get(label, 0.0) + sim
            label_counts[label] = label_counts.get(label, 0) + 1
            matched_examples.append({
                "example": self.examples[int(idx)],
                "intent_type": label,
                "similarity": round(sim, 4),
            })

        ranked = sorted(votes.items(), key=lambda x: x[1], reverse=True)
        top_label, top_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0
        total_score = max(sum(votes.values()), 1e-9)

        confidence = top_score / total_score
        margin = confidence - (second_score / total_score)
        top_similarity = max(x["similarity"] for x in matched_examples) if matched_examples else 0.0
        label_purity = label_counts.get(top_label, 0) / max(len(matched_examples), 1)

        low_confidence = (
            confidence < self.min_confidence
            or margin < self.min_margin
            or top_similarity < self.min_top_similarity
            or label_purity < self.min_label_purity
        )

        return {
            "route_status": "clarify" if low_confidence else "accept",
            "intent_type": top_label if not low_confidence else "need_clarification",
            "raw_intent_type": top_label,
            "confidence": round(confidence, 4),
            "margin": round(margin, 4),
            "top_similarity": round(top_similarity, 4),
            "label_purity": round(label_purity, 4),
            "low_confidence": low_confidence,
            "matched_examples": matched_examples,
        }
