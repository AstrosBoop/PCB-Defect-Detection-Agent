"""
检索评估脚本 — Golden Test Set 驱动
"""
import json
import time
from pathlib import Path
from typing import Dict, Any

from src.rag.knowledge_base import RAGKnowledgeBase


class RetrievalEvaluator:
    """检索评估器"""

    def __init__(self, kb: RAGKnowledgeBase, test_set_path: str = "data/processed/eval/golden_test.json"):
        self.kb = kb
        self.history_path = Path("data/processed/eval/eval_history.json")

        with open(test_set_path, "r", encoding="utf-8") as f:
            self.test_set = json.load(f)

    def run(self, top_k: int = 3) -> Dict[str, Any]:
        hits = 0
        reciprocal_ranks = []
        keyword_hits = 0
        total_keywords = 0

        results_detail = []

        for item in self.test_set:
            query = item["query"]
            expected_type = item["expected_type"]
            expected_keywords = item.get("expected_keywords", [])

            retrieved = self.kb.retrieve(query, top_k=top_k)

            hit = False
            rank = 0
            for i, r in enumerate(retrieved):
                doc_text = r["document"].lower()
                if expected_type.lower() in doc_text:
                    if not hit:
                        hit = True
                        rank = i + 1
                    break

            if hit:
                hits += 1
                reciprocal_ranks.append(1.0 / rank)

            kw_found = 0
            for kw in expected_keywords:
                combined = " ".join([r["document"] for r in retrieved])
                if kw in combined:
                    kw_found += 1
            keyword_hits += kw_found
            total_keywords += len(expected_keywords)

            results_detail.append({
                "query": query,
                "expected": expected_type,
                "hit": hit,
                "rank": rank,
                "top1_text": retrieved[0]["document"][:60] if retrieved else ""
            })

        n = len(self.test_set)
        hit_rate = hits / n if n > 0 else 0
        mrr = sum(reciprocal_ranks) / n if n > 0 else 0
        kw_cov = keyword_hits / total_keywords if total_keywords > 0 else 0

        result = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "collection": self.kb.collection_name,
            "chunk_count": self.kb.get_chunk_count(),
            "top_k": top_k,
            "total_queries": n,
            "hit_rate_at_k": round(hit_rate, 4),
            "mrr": round(mrr, 4),
            "keyword_coverage": round(kw_cov, 4),
            "details": results_detail
        }

        self._save_history(result)
        return result

    def _save_history(self, result: dict):
        self.history_path.parent.mkdir(parents=True, exist_ok=True)

        if self.history_path.exists():
            with open(self.history_path, "r", encoding="utf-8") as f:
                history = json.load(f)
        else:
            history = []

        history.append({k: v for k, v in result.items() if k != "details"})
        with open(self.history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)

    def get_history(self) -> list:
        if self.history_path.exists():
            with open(self.history_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return []
