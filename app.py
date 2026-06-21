"""
Gradio Web界面
"""
import gradio as gr
from pathlib import Path
import sys
import os

# 强制Hugging Face离线模式，避免网络连接问题
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'

# 添加src到路径
sys.path.append(str(Path(__file__).parent / "src"))

from detection.inference import DefectDetector
from rag.knowledge_base import RAGKnowledgeBase
from agent.inspector import QualityInspectionAgent, SimpleLLMClient


def load_models():
    """加载所有模型"""
    print("正在加载模型...")

    # 加载YOLO检测器
    detector = DefectDetector("data/models/best.pt")

    # 加载RAG知识库（延迟加载，避免网络连接）
    kb = RAGKnowledgeBase(lazy_load=True)
    kb.load("data/processed/vector_db")

    # 预先初始化 encoder（使用本地缓存，忽略网络错误）
    print("正在初始化文本编码器...")
    from sentence_transformers import SentenceTransformer
    import warnings
    warnings.filterwarnings('ignore')
    try:
        kb.encoder = SentenceTransformer(kb.embedding_model, local_files_only=True)
    except Exception:
        # 如果 local_files_only 失败，尝试普通加载（会重试但最终用缓存）
        kb.encoder = SentenceTransformer(kb.embedding_model)

    # 加载LLM客户端（使用 DeepSeek，国内可直连）
    llm = SimpleLLMClient(provider="deepseek")

    # 创建Agent
    agent = QualityInspectionAgent(detector, kb, llm)

    print("模型加载完成!")
    return agent


def inspect_image(image):
    """检测图像"""
    if image is None:
        return None, "请上传图像"

    try:
        # 保存临时图像
        temp_path = "temp_input.jpg"
        image.save(temp_path)

        # 执行检测
        result = agent.inspect(temp_path)

        # 返回可视化结果和报告
        return result['visualization_path'], result['report']

    except Exception as e:
        return None, f"检测失败: {str(e)}"


# 全局加载模型（启动时加载一次）
try:
    agent = load_models()
except Exception as e:
    print(f"模型加载失败: {e}")
    print("请先训练YOLO模型并构建知识库")
    agent = None


# 创建Gradio界面
with gr.Blocks(title="PCB缺陷智能检测系统") as demo:
    gr.Markdown("# 🔍 PCB缺陷智能检测Agent系统")
    gr.Markdown("上传PCB图像，系统将自动检测缺陷并生成质检报告")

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

    # 绑定事件
    detect_btn.click(
        fn=inspect_image,
        inputs=[input_image],
        outputs=[output_image, output_report]
    )

    gr.Markdown("""
    ## 使用说明
    1. 上传PCB电路板图像
    2. 点击"开始检测"按钮
    3. 查看检测结果和质检报告

    ## 技术栈
    - **检测**: YOLOv8
    - **知识检索**: RAG + Faiss
    - **报告生成**: GPT-3.5 / Claude
    """)


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True,
        max_threads=1
    )
