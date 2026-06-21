"""
RAG知识库构建脚本
"""
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import json
from pathlib import Path


# PCB缺陷知识库
DEFECT_KNOWLEDGE = {
    "open": {
        "name": "开路",
        "description": "电路线路断开，导致电流无法通过",
        "causes": ["蚀刻过度", "机械损伤", "设计缺陷"],
        "severity": "高",
        "solutions": ["返工修复或报废", "检查蚀刻工艺参数", "优化PCB设计"]
    },
    "short": {
        "name": "短路",
        "description": "不应连接的线路之间形成导通",
        "causes": ["蚀刻不足", "焊接桥接", "污染"],
        "severity": "高",
        "solutions": ["清除多余铜箔", "检查蚀刻液浓度", "改进焊接工艺"]
    },
    "mousebite": {
        "name": "鼠咬",
        "description": "PCB边缘出现不规则的缺口",
        "causes": ["钻孔位置偏移", "分板工艺不当"],
        "severity": "中",
        "solutions": ["调整钻孔参数", "优化分板流程"]
    },
    "spur": {
        "name": "毛刺",
        "description": "铜箔边缘出现尖锐突起",
        "causes": ["蚀刻不均匀", "铜箔质量问题"],
        "severity": "中",
        "solutions": ["优化蚀刻工艺", "更换铜箔供应商"]
    },
    "spurious_copper": {
        "name": "杂散铜",
        "description": "不应存在的铜箔残留",
        "causes": ["蚀刻不彻底", "掩膜问题"],
        "severity": "中",
        "solutions": ["延长蚀刻时间", "检查掩膜质量"]
    },
    "pinhole": {
        "name": "针孔",
        "description": "铜箔上的微小孔洞",
        "causes": ["电镀不均", "基材缺陷"],
        "severity": "低",
        "solutions": ["改进电镀工艺", "检查基材质量"]
    }
}


class RAGKnowledgeBase:
    """RAG知识库"""

    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2", lazy_load: bool = False):
        """初始化知识库"""
        self.embedding_model = embedding_model
        self.encoder = None if lazy_load else SentenceTransformer(embedding_model)
        self.knowledge = DEFECT_KNOWLEDGE
        self.index = None
        self.documents = []

    def build(self, save_path: str = "data/processed/vector_db"):
        """构建向量索引"""
        # 准备文档
        self.documents = []
        for defect_type, info in self.knowledge.items():
            doc = f"{info['name']}: {info['description']}"
            self.documents.append({
                'type': defect_type,
                'text': doc,
                'info': info
            })

        # 向量化
        texts = [doc['text'] for doc in self.documents]
        embeddings = self.encoder.encode(texts)

        # 构建Faiss索引
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings.astype('float32'))

        # 保存
        Path(save_path).mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, f"{save_path}/index.faiss")

        with open(f"{save_path}/documents.json", 'w', encoding='utf-8') as f:
            json.dump(self.documents, f, ensure_ascii=False, indent=2)

        print(f"知识库构建完成，共 {len(self.documents)} 条记录")
        print(f"保存至: {save_path}")

    def load(self, load_path: str = "data/processed/vector_db"):
        """从磁盘加载索引"""
        import os
        index_path = f"{load_path}/index.faiss"
        doc_path = f"{load_path}/documents.json"

        if not os.path.exists(index_path) or not os.path.exists(doc_path):
            raise FileNotFoundError(f"索引文件不存在: {load_path}")

        self.index = faiss.read_index(index_path)
        with open(doc_path, 'r', encoding='utf-8') as f:
            self.documents = json.load(f)

        print(f"知识库加载完成，共 {len(self.documents)} 条记录")

    def retrieve(self, query: str, top_k: int = 3):
        """检索相关知识"""
        if self.encoder is None:
            self.encoder = SentenceTransformer(self.embedding_model)

        query_vec = self.encoder.encode([query])
        distances, indices = self.index.search(query_vec.astype('float32'), top_k)

        results = []
        for idx, dist in zip(indices[0], distances[0]):
            results.append({
                'document': self.documents[idx],
                'distance': float(dist)
            })

        return results


if __name__ == "__main__":
    # 构建知识库
    kb = RAGKnowledgeBase()
    kb.build()

    # 测试检索
    results = kb.retrieve("电路断开")
    print("\n检索测试:")
    for r in results:
        print(f"- {r['document']['info']['name']}: {r['document']['info']['description']}")
