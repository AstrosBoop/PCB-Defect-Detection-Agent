"""
多模态视觉 LLM — 缺陷图片->文字描述
"""
import os
import base64
import yaml
from abc import ABC, abstractmethod


class BaseVisionLLM(ABC):
    """Vision LLM 抽象接口"""

    @abstractmethod
    def describe(self, image_path: str, defect_type: str = "") -> str:
        pass


class GeminiVision(BaseVisionLLM):
    """Gemini Vision（推荐：免费额度）"""

    def __init__(self, model: str = "gemini-2.0-flash"):
        self.model = model
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY 未设置")

        import openai
        self.client = openai.OpenAI(
            api_key=api_key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
        )

    def describe(self, image_path: str, defect_type: str = "") -> str:
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode()

        prompt = f"请用一段中文描述这张PCB电路板图片中的缺陷特征，特别是{defect_type}相关的视觉表现。50字以内。"
        if not defect_type:
            prompt = "请用一段中文描述这张PCB电路板图片中的缺陷特征。50字以内。"

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}}
                ]
            }],
            max_tokens=150
        )
        return response.choices[0].message.content


class OllamaVision(BaseVisionLLM):
    """Ollama 本地视觉模型"""

    def __init__(self, model: str = "llava"):
        self.model = model
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    def describe(self, image_path: str, defect_type: str = "") -> str:
        import requests

        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode()

        prompt = f"用中文描述这张PCB电路板图片中的{defect_type}缺陷特征。50字以内。" if defect_type else "用中文描述这张PCB电路板图片中的缺陷特征。50字以内。"

        resp = requests.post(
            f"{self.base_url}/api/generate",
            json={"model": self.model, "prompt": prompt, "images": [img_b64], "stream": False},
            timeout=30
        )
        return resp.json().get("response", "")


class NoOpVision(BaseVisionLLM):
    """空操作（未启用多模态时）"""

    def describe(self, image_path: str, defect_type: str = "") -> str:
        return ""


def create_vision_llm(config_path: str = "config/rag.yaml") -> BaseVisionLLM:
    """工厂函数：根据配置创建 Vision LLM"""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    vision_cfg = cfg.get("vision", {})
    if not vision_cfg.get("enabled", False):
        return NoOpVision()

    provider = vision_cfg["providers"]["primary"]
    if provider == "gemini":
        return GeminiVision()
    elif provider == "ollama":
        model = vision_cfg.get("ollama_model", "llava")
        return OllamaVision(model=model)
    else:
        return NoOpVision()
