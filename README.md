# PCB缺陷智能检测Agent系统

基于YOLOv8与RAG的PCB电路板缺陷检测与质检报告生成系统

## 项目简介

本项目构建了一套完整的工业质检Agent系统，融合目标检测、知识检索与大语言模型，实现：
- PCB缺陷自动检测与定位
- 缺陷知识自动检索与匹配
- 质检报告智能生成

## 技术栈

- **目标检测**: YOLOv8, PyTorch
- **知识检索**: LangChain, Faiss, Sentence-Transformers
- **大语言模型**: OpenAI API / Claude API
- **可视化**: Gradio, Matplotlib

## 项目结构

```
PCB-Defect-Detection-Agent/
├── data/
│   ├── raw/              # 原始数据集
│   ├── processed/        # 处理后的数据
│   └── models/           # 训练好的模型
├── src/
│   ├── detection/        # YOLO检测模块
│   ├── rag/              # RAG检索模块
│   ├── agent/            # Agent决策模块
│   └── utils/            # 工具函数
├── configs/              # 配置文件
├── notebooks/            # Jupyter实验笔记
└── outputs/              # 输出结果
    ├── reports/          # 生成的报告
    └── visualizations/   # 可视化结果
```

## 快速开始

### 1. 环境配置

```bash
# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt

# 配置环境变量
cp .env.example .env
# 编辑 .env 填入你的API密钥
```

### 2. 数据集准备

下载PCB缺陷数据集（推荐使用Roboflow）：

```python
# 方式1: Roboflow
pip install roboflow
python src/utils/download_dataset.py

# 方式2: 手动下载
# 将数据集放入 data/raw/ 目录
```

### 3. 训练YOLO模型

```bash
python src/detection/train.py --config configs/yolo_config.yaml
```

### 4. 构建RAG知识库

```bash
python src/rag/build_knowledge_base.py
```

### 5. 运行完整系统

```bash
python app.py
```

访问 http://localhost:7860 查看Gradio界面

## 开发路线图

- [x] 项目框架搭建
- [ ] YOLO模型训练与微调
- [ ] RAG知识库构建
- [ ] LLM Agent集成
- [ ] Gradio界面开发
- [ ] 性能优化与部署

## 许可证

MIT License
