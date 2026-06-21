"""
Agent主流程
"""
import os
from pathlib import Path
from typing import List, Dict
import json
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()


class QualityInspectionAgent:
    """质检Agent"""

    def __init__(self, detector, knowledge_base, llm_client):
        """
        初始化Agent

        Args:
            detector: YOLO检测器
            knowledge_base: RAG知识库
            llm_client: LLM客户端
        """
        self.detector = detector
        self.kb = knowledge_base
        self.llm = llm_client

    def inspect(self, image_path: str) -> Dict:
        """
        执行完整的质检流程

        Args:
            image_path: 图像路径

        Returns:
            质检结果字典
        """
        # Step 1: 视觉检测
        print("Step 1: 执行缺陷检测...")
        detections, yolo_results = self.detector.detect(image_path)
        print(f"检测到 {len(detections)} 个缺陷")

        # Step 2: 知识检索
        print("\nStep 2: 检索相关知识...")
        enriched_detections = []
        for det in detections:
            # 检索该缺陷类型的知识
            query = f"{det['class_name']} 缺陷特征"
            knowledge = self.kb.retrieve(query, top_k=1)

            enriched_det = {
                **det,
                'knowledge': knowledge[0]['document']['info'] if knowledge else None
            }
            enriched_detections.append(enriched_det)

        # Step 3: 生成报告
        print("\nStep 3: 生成质检报告...")
        report = self.generate_report(enriched_detections)

        # Step 4: 可视化
        vis_path = "outputs/visualizations/latest_detection.jpg"
        self.detector.visualize(image_path, detections, vis_path)

        return {
            'detections': enriched_detections,
            'report': report,
            'visualization_path': vis_path
        }

    def generate_report(self, detections: List[Dict]) -> str:
        """
        生成质检报告

        Args:
            detections: 检测结果列表

        Returns:
            报告文本
        """
        if not detections:
            return "未检测到缺陷，PCB板质量合格。"

        # 构建prompt
        prompt = self._build_prompt(detections)

        # 调用LLM
        report = self.llm.generate(prompt)

        return report

    def _build_prompt(self, detections: List[Dict]) -> str:
        """构建LLM prompt"""
        prompt = """你是一个专业的PCB质检工程师。根据以下检测结果生成质检报告。

检测结果：
"""
        for i, det in enumerate(detections, 1):
            prompt += f"\n{i}. 缺陷类型: {det['class_name']}"
            prompt += f"\n   置信度: {det['confidence']:.2%}"
            prompt += f"\n   位置: {det['bbox']}"

            if det.get('knowledge'):
                k = det['knowledge']
                prompt += f"\n   描述: {k['description']}"
                prompt += f"\n   可能原因: {', '.join(k['causes'])}"
                prompt += f"\n   严重程度: {k['severity']}"

        prompt += """

请生成一份专业的质检报告，包括：
1. 缺陷总结（简要说明检测到的缺陷类型和数量）
2. 严重程度评估（综合评估为：低/中/高）
3. 影响分析（这些缺陷可能对PCB功能造成的影响）
4. 处理建议（具体的返工或改进措施）

报告要求：
- 语言专业、简洁
- 重点突出高严重度缺陷
- 给出可操作的建议
"""
        return prompt


class SimpleLLMClient:
    """简单的LLM客户端（支持OpenAI、Anthropic、Gemini、DeepSeek）"""

    PROVIDERS = {
        "openai":   {"base_url": None,                                        "model": "gpt-3.5-turbo",              "key_env": "OPENAI_API_KEY"},
        "anthropic":{"base_url": None,                                        "model": "claude-3-haiku-20240307",    "key_env": "ANTHROPIC_API_KEY"},
        "gemini":   {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/", "model": "gemini-2.0-flash", "key_env": "GEMINI_API_KEY"},
        "deepseek": {"base_url": "https://api.deepseek.com",                  "model": "deepseek-chat",              "key_env": "DEEPSEEK_API_KEY"},
    }

    def __init__(self, provider: str = "gemini"):
        import openai
        self.provider = provider
        cfg = self.PROVIDERS[provider]
        kwargs = {"api_key": os.getenv(cfg["key_env"])}
        if cfg["base_url"]:
            kwargs["base_url"] = cfg["base_url"]
        self.client = openai.OpenAI(**kwargs)
        self.model = cfg["model"]

    def generate(self, prompt: str) -> str:
        """生成文本"""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1024,
        )
        return response.choices[0].message.content
