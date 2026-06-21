"""
端到端测试：从 Ingestion 到检索评估全链路
"""
from src.rag.knowledge_base import RAGKnowledgeBase
from src.rag.ingestion_pipeline import IngestionPipeline
from src.rag.eval_retrieval import RetrievalEvaluator


def test_empty_kb():
    kb = RAGKnowledgeBase(lazy_load=True)
    kb.delete_collection()
    count = kb.get_chunk_count()
    assert count == 0, f"删除后应无 chunk，实际: {count}"
    print("[PASS] 空知识库测试")


def test_ingestion_pipeline():
    kb = RAGKnowledgeBase(lazy_load=True)
    kb.delete_collection()
    kb.get_or_create_collection()

    import tempfile
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write("""第1章 PCB缺陷概述

1.1 开路
开路缺陷是指电路线路断开，导致电流无法通过。常见原因包括蚀刻过度、机械损伤和设计缺陷。处理方案：返工修复或报废、优化PCB设计。

1.2 短路
短路缺陷是指不应连接的线路之间形成导通。常见原因有蚀刻不足、焊接桥接和污染。处理方案：清除多余铜箔、改进焊接工艺。

第2章 验收标准

2.1 缺陷严重程度分类
致命缺陷（如开路、短路）必须返工。中等缺陷（如鼠咬、毛刺）可评估后决定是否放行。轻微缺陷（如针孔）按客户要求处理。
""")
        tmp_path = f.name

    print(f"临时测试文件: {tmp_path}")

    count_before = kb.get_chunk_count()

    pipeline = IngestionPipeline()
    text = open(tmp_path, encoding="utf-8").read()
    clean = pipeline.clean_text(text)
    chapters = pipeline.split_by_chapters(clean)

    chunks = []
    for ch in chapters:
        if len(ch["text"]) < 20:
            continue
        chunks.extend(pipeline.chunk_text(ch["text"], "test.txt", ch["section"]))

    assert len(chunks) > 0, "应生成至少1个chunk"

    encoder = pipeline._get_encoder()
    texts = [c["text"] for c in chunks]
    embeddings = encoder.encode(texts).tolist()
    kb.add_documents(chunks, embeddings)

    count_after = kb.get_chunk_count()
    assert count_after > count_before, f"入库后 chunk 数应增加，前: {count_before} 后: {count_after}"
    print(f"[PASS] 管道测试：生成 {len(chunks)} 个 chunk")


def test_retrieval():
    kb = RAGKnowledgeBase(lazy_load=True)
    count = kb.get_chunk_count()
    if count == 0:
        print("[SKIP] 检索测试（知识库为空）")
        return

    results = kb.retrieve("开路缺陷怎么处理", top_k=3)
    assert len(results) > 0, "应返回至少1条结果"
    print(f"[PASS] 检索测试：top-1 = {results[0]['document'][:50]}...")


def test_evaluation():
    kb = RAGKnowledgeBase(lazy_load=True)
    count = kb.get_chunk_count()
    if count < 3:
        print("[SKIP] 评估测试（chunk 不足）")
        return

    evaluator = RetrievalEvaluator(kb)
    result = evaluator.run(top_k=3)
    print(f"[PASS] 评估测试：Hit Rate@3 = {result['hit_rate_at_k']:.2%}, MRR = {result['mrr']:.4f}")


if __name__ == "__main__":
    print("=== 端到端测试 ===\n")
    test_empty_kb()
    test_ingestion_pipeline()
    test_retrieval()
    test_evaluation()
    print("\n=== 全部测试完成 ===")
