"""
文档摄取管道 — PDF提取 -> 清洗 -> 分块 -> Embedding -> Chroma入库
"""
import re
import json
import hashlib
import yaml
from pathlib import Path

import fitz
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.rag.knowledge_base import RAGKnowledgeBase


class IngestionPipeline:
    """文档摄取管道"""

    def __init__(self, config_path: str = "config/rag.yaml"):
        self.cfg = self._load_config(config_path)
        self.embedding_model = self.cfg["embedding"]["model"]
        self.encoder = None

        self.log_path = Path("data/ingestion_log.json")
        self._load_log()

        self.kb = RAGKnowledgeBase(config_path, lazy_load=True)

    def _load_config(self, path: str) -> dict:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def _load_log(self):
        if self.log_path.exists():
            with open(self.log_path, "r", encoding="utf-8") as f:
                self.log = json.load(f)
        else:
            self.log = {"processed_files": {}, "chunk_hashes": {}}

    def _save_log(self):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "w", encoding="utf-8") as f:
            json.dump(self.log, f, ensure_ascii=False, indent=2)

    def _get_encoder(self):
        if self.encoder is None:
            self.encoder = SentenceTransformer(
                self.embedding_model, local_files_only=True
            )
        return self.encoder

    def _hash_text(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def extract_text(self, pdf_path: str) -> str:
        doc = fitz.open(pdf_path)
        full_text = []
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text()
            full_text.append(text)
        doc.close()
        return "\n\n".join(full_text)

    def clean_text(self, text: str) -> str:
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r'(?<![。！？\n])\n(?![。！？\n])', '', text)
        text = re.sub(r'[ \t]+', ' ', text)
        return text.strip()

    def split_by_chapters(self, text: str) -> list[dict]:
        pattern = self.cfg["chunking"]["chapter_pattern"]
        parts = re.split(f'({pattern}.*?)\n', text)

        chapters = []
        current_title = "前言"
        current_text = ""

        for part in parts:
            if re.match(pattern, part):
                if current_text.strip():
                    chapters.append({"section": current_title, "text": current_text.strip()})
                current_title = part.strip()
                current_text = ""
            else:
                current_text += part

        if current_text.strip():
            chapters.append({"section": current_title, "text": current_text.strip()})

        if not chapters:
            return [{"section": "全文", "text": text}]

        return chapters

    def chunk_text(self, text: str, source: str, section: str, page_hint: int = 0) -> list[dict]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.cfg["chunking"]["chunk_size"],
            chunk_overlap=self.cfg["chunking"]["chunk_overlap"],
            separators=["\n\n", "\n", "。", ".", " "],
            length_function=len,
        )

        raw_chunks = splitter.split_text(text)
        chunks = []
        for i, c in enumerate(raw_chunks):
            h = self._hash_text(c)
            safe_section = section.replace(' ', '_')[:30]
            chunk_id = f"{source.replace('.pdf','')}_{safe_section}_c{i}"
            chunks.append({
                "text": c,
                "source": source,
                "section": section,
                "page": page_hint,
                "chunk_id": chunk_id,
                "hash": h,
                "chunk_index": i
            })
        return chunks

    def ingest_pdf(self, pdf_path: str, force: bool = False) -> dict:
        source_name = Path(pdf_path).name

        if source_name in self.log["processed_files"] and not force:
            print(f"> 跳过 {source_name}（已处理）")
            return {"status": "skipped", "file": source_name, "chunks_added": 0}

        print(f"=== 摄入 {source_name} ===")

        print("[1/5] 提取文本...")
        raw_text = self.extract_text(pdf_path)

        print("[2/5] 清洗文本...")
        clean = self.clean_text(raw_text)

        print("[3/5] 按章节切分 + 递归分块...")
        if self.cfg["chunking"]["chapter_split"]:
            chapters = self.split_by_chapters(clean)
        else:
            chapters = [{"section": "全文", "text": clean}]

        all_chunks = []
        for ch in chapters:
            if len(ch["text"]) < 20:
                continue
            chunks = self.chunk_text(ch["text"], source_name, ch["section"])
            all_chunks.extend(chunks)

        print(f"  生成 {len(all_chunks)} 个 chunk")

        print("[4/5] 去重 + 滤新 chunk...")
        new_chunks = []
        for c in all_chunks:
            if c["hash"] not in self.log["chunk_hashes"]:
                new_chunks.append(c)
                self.log["chunk_hashes"][c["hash"]] = c["chunk_id"]

        if not new_chunks:
            print("  所有 chunk 已存在，跳过")
            self.log["processed_files"][source_name] = {"total_chunks": len(all_chunks), "new_chunks": 0}
            self._save_log()
            return {"status": "no_new", "file": source_name, "chunks_added": 0}

        print(f"  {len(new_chunks)} 个新 chunk（跳过 {len(all_chunks) - len(new_chunks)} 个重复）")

        print("[5/5] Embedding + Chroma 入库...")
        encoder = self._get_encoder()
        texts = [c["text"] for c in new_chunks]
        embeddings = encoder.encode(texts, batch_size=self.cfg["embedding"]["batch_size"]).tolist()
        self.kb.add_documents(new_chunks, embeddings)

        self.log["processed_files"][source_name] = {"total_chunks": len(all_chunks), "new_chunks": len(new_chunks)}
        self._save_log()

        print(f"=== 完成：新增 {len(new_chunks)} 条到 collection '{self.kb.collection_name}' ===\n")
        return {"status": "ok", "file": source_name, "chunks_added": len(new_chunks)}
