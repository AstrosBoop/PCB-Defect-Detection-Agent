"""
Gradio Web界面 — 三 Tab：缺陷检测 / 检索评估 / 知识库管理
"""
import gradio as gr
from pathlib import Path
import sys
import os

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'

sys.path.append(str(Path(__file__).parent / "src"))

from detection.inference import DefectDetector
from rag.knowledge_base import RAGKnowledgeBase
from rag.ingestion_pipeline import IngestionPipeline
from rag.vision_llm import create_vision_llm
from rag.eval_retrieval import RetrievalEvaluator
from agent.inspector import QualityInspectionAgent, SimpleLLMClient


def load_models():
    print("正在加载模型...")
    detector = DefectDetector("data/models/best.pt")

    kb = RAGKnowledgeBase(lazy_load=True)
    kb.get_or_create_collection()

    print("正在初始化文本编码器...")
    from sentence_transformers import SentenceTransformer
    import warnings
    warnings.filterwarnings('ignore')
    try:
        kb.encoder = SentenceTransformer(kb.embedding_model, local_files_only=True)
    except Exception:
        kb.encoder = SentenceTransformer(kb.embedding_model)

    llm = SimpleLLMClient(provider="deepseek")
    agent = QualityInspectionAgent(detector, kb, llm)

    print("模型加载完成!")
    return agent, kb


try:
    agent, kb = load_models()
except Exception as e:
    print(f"模型加载失败: {e}")
    print("请先训练YOLO模型并运行 Ingestion Pipeline")
    agent, kb = None, None


# === Tab 1: 缺陷检测 ===
def inspect_image(image):
    if image is None:
        return None, "请上传图像"
    try:
        temp_path = "temp_input.jpg"
        image.save(temp_path)
        result = agent.inspect(temp_path)
        return result['visualization_path'], result['report']
    except Exception as e:
        return None, f"检测失败: {str(e)}"


# === Tab 2: 检索评估 ===
def run_evaluation(top_k):
    evaluator = RetrievalEvaluator(kb)
    result = evaluator.run(top_k=int(top_k))

    summary = f"""## 评估结果

| 指标 | 数值 | 目标 |
|------|------|------|
| Hit Rate@{top_k} | {result['hit_rate_at_k']:.2%} | >=85% |
| MRR | {result['mrr']:.4f} | >=0.70 |
| 关键字覆盖率 | {result['keyword_coverage']:.2%} | >=75% |

**查询总数**: {result['total_queries']}
**知识库chunk数**: {result['chunk_count']}
**评估时间**: {result['timestamp']}
"""

    detail_lines = ["| 查询 | 期望类型 | 命中 | 排名 | Top-1 内容 |", "|------|---------|------|------|-----------|"]
    for d in result['details']:
        hit_icon = "v" if d['hit'] else "x"
        detail_lines.append(f"| {d['query']} | {d['expected']} | {hit_icon} | {d['rank']} | {d['top1_text']}... |")
    detail_text = "\n".join(detail_lines)

    history = evaluator.get_history()
    history_text = "| 时间 | Hit Rate | MRR | KW Cov | Chunks |\n|------|----------|-----|--------|--------|\n"
    for h in history[-10:]:
        history_text += f"| {h['timestamp']} | {h['hit_rate_at_k']:.2%} | {h['mrr']:.4f} | {h['keyword_coverage']:.2%} | {h['chunk_count']} |\n"

    return summary, detail_text, history_text


# === Tab 3: 知识库管理 ===
def refresh_chunks(source_filter):
    chunks = kb.list_chunks(source=source_filter if source_filter else None)
    if not chunks:
        return "暂无 chunk，请先导入文档", gr.update(choices=[])

    lines = [f"**共 {len(chunks)} 个 chunk**\n"]
    chunk_ids = []
    for i, c in enumerate(chunks):
        meta = c.get("metadata", {})
        lines.append(f"**{i+1}.** `{c['id']}`")
        lines.append(f"  来源: {meta.get('source', 'N/A')} | 章节: {meta.get('section','N/A')}")
        lines.append(f"  内容: {c['text'][:100]}...")
        lines.append("---")
        chunk_ids.append(c['id'])

    return "\n".join(lines), gr.update(choices=chunk_ids, value=chunk_ids[0] if chunk_ids else None)


def delete_selected_chunk(chunk_id):
    if not chunk_id:
        return "请先选择一个 chunk"
    try:
        kb.delete_chunk(chunk_id)
        return f"已删除 chunk: {chunk_id}"
    except Exception as e:
        return f"删除失败: {e}"


def ingest_new_document(pdf_file):
    if pdf_file is None:
        return "请上传 PDF 文件"
    try:
        pipeline = IngestionPipeline()
        result = pipeline.ingest_pdf(pdf_file.name, force=True)
        return f"摄入完成: {result['file']}，新增 {result['chunks_added']} 个 chunk"
    except Exception as e:
        return f"摄入失败: {e}"


# === 构建 Gradio UI ===
with gr.Blocks(title="PCB缺陷智能检测系统") as demo:
    gr.Markdown("# PCB缺陷智能检测系统")

    with gr.Tab("缺陷检测"):
        gr.Markdown("上传PCB图像，自动检测缺陷并生成质检报告")
        with gr.Row():
            with gr.Column():
                input_image = gr.Image(type="pil", label="上传PCB图像")
                detect_btn = gr.Button("开始检测", variant="primary")
            with gr.Column():
                output_image = gr.Image(label="检测结果")
                output_report = gr.Textbox(
                    label="质检报告",
                    lines=15,
                    placeholder="检测报告将显示在这里..."
                )
        detect_btn.click(fn=inspect_image, inputs=[input_image], outputs=[output_image, output_report])

        gr.Markdown("### 技术栈\n- 检测: YOLO11 | 检索: Chroma + SentenceTransformer | 报告: LLM生成 | 知识源: GB/T 4588")

    with gr.Tab("检索评估"):
        gr.Markdown("评估当前知识库的检索质量")
        with gr.Row():
            top_k_slider = gr.Dropdown(choices=["1","3","5"], value="3", label="Top-K")
            eval_btn = gr.Button("运行评估", variant="primary")

        eval_summary = gr.Markdown()
        eval_details = gr.Markdown(label="逐条结果", visible=True)
        eval_history = gr.Markdown(label="历史趋势", visible=True)

        eval_btn.click(fn=run_evaluation, inputs=[top_k_slider], outputs=[eval_summary, eval_details, eval_history])

    with gr.Tab("知识库管理"):
        gr.Markdown("管理向量知识库中的文档")
        with gr.Row():
            with gr.Column(scale=1):
                source_filter = gr.Textbox(label="按来源过滤（可选）", placeholder="例如: GB-T-4588.pdf")
                refresh_btn = gr.Button("刷新列表", variant="secondary")
                gr.Markdown("---")
                pdf_upload = gr.File(label="导入新PDF文档", file_types=[".pdf"])
                ingest_btn = gr.Button("开始导入", variant="primary")
                ingest_status = gr.Textbox(label="导入状态", lines=2)

            with gr.Column(scale=2):
                chunk_list = gr.Markdown(label="Chunk 列表", value="点击'刷新列表'查看")
                chunk_selector = gr.Dropdown(label="选择要删除的 chunk", choices=[], interactive=True)
                delete_btn = gr.Button("删除选中 chunk", variant="stop")
                delete_status = gr.Textbox(label="操作结果", lines=1)

        refresh_btn.click(fn=refresh_chunks, inputs=[source_filter], outputs=[chunk_list, chunk_selector])
        delete_btn.click(fn=delete_selected_chunk, inputs=[chunk_selector], outputs=[delete_status])
        ingest_btn.click(fn=ingest_new_document, inputs=[pdf_upload], outputs=[ingest_status])


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True,
        max_threads=1
    )
