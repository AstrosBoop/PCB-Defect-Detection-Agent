"""
RAG知识库 — 基于 Chroma 向量数据库
"""
import os
import yaml
from pathlib import Path
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings as ChromaSettings


class RAGKnowledgeBase:
    """RAG知识库（Chroma 后端）"""

    def __init__(self, config_path: str = "config/rag.yaml", lazy_load: bool = False):
        self.config_path = config_path
        self.cfg = self._load_config(config_path)

        self.embedding_model = self.cfg["embedding"]["model"]
        self.encoder = None if lazy_load else SentenceTransformer(
            self.embedding_model, local_files_only=True
        )

        self.collection_name = self.cfg["retrieval"]["collection_name"]
        self.db_path = os.path.abspath("data/processed/vector_db")
        os.makedirs(self.db_path, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=self.db_path,
            settings=ChromaSettings(anonymized_telemetry=False)
        )

        self.collection = None

    def _load_config(self, path: str) -> dict:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def get_or_create_collection(self):
        """获取或创建 collection"""
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        return self.collection

    def add_documents(self, chunks: list[dict], embeddings: list[list[float]]):
        """批量添加文档到 Chroma"""
        if self.collection is None:
            self.get_or_create_collection()

        ids = [c["chunk_id"] for c in chunks]
        documents = [c["text"] for c in chunks]
        metadatas = [{
            "source": c.get("source", ""),
            "section": c.get("section", ""),
            "page": c.get("page", 0),
            "hash": c.get("hash", ""),
            "chunk_index": c.get("chunk_index", 0)
        } for c in chunks]

        self.collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

    def retrieve(self, query: str, top_k: int = None, where: dict = None):
        """检索相关知识"""
        if self.encoder is None:
            self.encoder = SentenceTransformer(
                self.embedding_model, local_files_only=True
            )

        if top_k is None:
            top_k = self.cfg["retrieval"]["top_k"]

        query_vec = self.encoder.encode([query]).tolist()

        if self.collection is None:
            self.get_or_create_collection()

        results = self.collection.query(
            query_embeddings=query_vec,
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"]
        )

        formatted = []
        if results["ids"] and results["ids"][0]:
            for i in range(len(results["ids"][0])):
                formatted.append({
                    "id": results["ids"][0][i],
                    "document": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i]
                })

        return formatted

    def get_chunk_count(self) -> int:
        """获取 chunk 总数"""
        if self.collection is None:
            self.get_or_create_collection()
        return self.collection.count()

    def list_chunks(self, source: str = None) -> list:
        """列出所有 chunk"""
        if self.collection is None:
            self.get_or_create_collection()

        where = {"source": source} if source else None
        result = self.collection.get(where=where, include=["documents", "metadatas"])
        chunks = []
        if result["ids"]:
            for i in range(len(result["ids"])):
                chunks.append({
                    "id": result["ids"][i],
                    "text": result["documents"][i],
                    "metadata": result["metadatas"][i]
                })
        return chunks

    def delete_chunk(self, chunk_id: str):
        """删除单个 chunk"""
        if self.collection is None:
            self.get_or_create_collection()
        self.collection.delete(ids=[chunk_id])

    def delete_collection(self):
        """删除整个 collection"""
        try:
            self.client.delete_collection(self.collection_name)
            self.collection = None
        except Exception:
            pass
