# PCB 缺陷智能检测 Agent

一个面向 PCB 工业质检场景的智能检测系统。项目将 YOLO11 目标检测、Chroma 向量检索和大语言模型串联起来，可完成缺陷定位、标准知识检索、质检报告生成，并提供知识库管理与检索质量评估界面。

## 核心功能

- 使用 YOLO11 检测并标注 PCB 图像中的缺陷
- 根据缺陷类型和检测置信度检索对应的工艺处理方案、验收标准或误判特征
- 基于检索结果生成带参考来源和章节信息的质检报告
- 从 PDF 提取、清洗、分块并去重，将标准文档写入 Chroma 知识库
- 通过 Golden Test Set 计算 Hit Rate@K、MRR 和关键字覆盖率
- 在 Gradio 中提供缺陷检测、检索评估、知识库管理三个功能页
- 包含 Gemini 与 Ollama/LLaVA 视觉模型适配模块（实验性，默认关闭，尚未接入检测主流程）

## 系统流程

```text
PCB 图像
   │
   ▼
YOLO11 缺陷检测
   │
   ├─ 高置信度：检索工艺处理方案与验收标准
   └─ 低置信度：检索识别特征与常见误判
   │
   ▼
Chroma + SentenceTransformer 知识检索
   │
   ▼
LLM 生成带来源引用的质检报告
```

## 技术栈

| 模块 | 技术 |
| --- | --- |
| 缺陷检测 | YOLO11、Ultralytics、PyTorch、OpenCV |
| 知识检索 | Chroma、LangChain、SentenceTransformers |
| 文档摄取 | PyMuPDF、递归文本分块、SHA-256 去重 |
| 报告生成 | OpenAI、Anthropic、Gemini、DeepSeek |
| 视觉模型适配 | Gemini Vision、Ollama/LLaVA（实验性） |
| 应用界面 | Gradio |
| 检索评估 | Hit Rate@K、MRR、关键字覆盖率 |

## 项目结构

```text
PCB-Defect-Detection-Agent/
├── app.py                         # Gradio 三标签页应用
├── config/
│   └── rag.yaml                   # 分块、向量化、检索与视觉模型配置
├── configs/
│   └── yolo_config.yaml           # YOLO11 训练配置
├── data/
│   ├── raw/                       # 原始数据集（默认不提交）
│   ├── models/                    # 训练权重（默认不提交）
│   └── processed/
│       └── eval/golden_test.json  # 检索评估测试集
├── src/
│   ├── agent/inspector.py         # 检测、检索与报告生成主流程
│   ├── detection/                 # YOLO 训练和推理
│   ├── rag/                       # 知识库、摄取、评估与视觉 LLM
│   └── utils/                     # 数据集下载工具
├── outputs/                       # 报告与检测可视化输出
├── runs/                          # YOLO 训练/验证结果
└── test_pipeline_e2e.py           # RAG 端到端测试
```

## 快速开始

### 1. 克隆并安装依赖

```bash
git clone https://github.com/AstrosBoop/PCB-Defect-Detection-Agent.git
cd PCB-Defect-Detection-Agent

python -m venv .venv
```

激活虚拟环境：

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate
```

安装依赖：

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
# Windows PowerShell
Copy-Item .env.example .env

# Linux / macOS
cp .env.example .env
```

编辑 `.env`，至少配置当前应用默认使用的 DeepSeek 密钥：

```dotenv
DEEPSEEK_API_KEY=your_deepseek_api_key_here
```

项目同时预留了 `OPENAI_API_KEY`、`ANTHROPIC_API_KEY` 和 `GEMINI_API_KEY`。如需切换文本模型提供商，可修改 `app.py` 中 `SimpleLLMClient(provider="deepseek")` 的 provider；可选值为 `openai`、`anthropic`、`gemini` 和 `deepseek`。

### 3. 准备 YOLO 模型

将训练好的权重放到：

```text
data/models/best.pt
```

如需自行训练，先在 `configs/yolo_config.yaml` 中修改数据集路径，然后运行：

```bash
python src/detection/train.py --config configs/yolo_config.yaml
```

默认训练配置使用 `yolo11n.pt`、640 像素输入、50 个 epoch。

### 4. 导入知识文档

启动应用后，可在“知识库管理”页面直接上传 PDF。摄取管道会依次执行文本提取、清洗、章节切分、递归分块、SHA-256 去重、Embedding 和 Chroma 入库。

默认 RAG 参数位于 `config/rag.yaml`：

- Embedding 模型：`all-MiniLM-L6-v2`
- 默认 Top-K：`3`
- 分块大小：`500`
- 重叠长度：`50`
- 高低置信度分界：`0.7`

> 应用默认启用 Hugging Face 离线模式。首次运行前，请确保 Embedding 模型已在本机缓存；文档摄取也会优先从本地缓存加载模型。

### 5. 启动应用

```bash
python app.py
```

浏览器访问 [http://127.0.0.1:7860](http://127.0.0.1:7860)。

## 界面说明

### 缺陷检测

上传 PCB 图像后，系统执行目标检测、置信度分流检索和 LLM 报告生成，并返回缺陷标注图与质检报告。

### 检索评估

使用 `data/processed/eval/golden_test.json` 作为测试集，支持选择 Top-1、Top-3 或 Top-5，并展示：

- Hit Rate@K
- Mean Reciprocal Rank（MRR）
- 关键字覆盖率
- 单条查询结果和历史评估记录

### 知识库管理

支持按来源筛选 Chunk、查看来源及章节、删除指定 Chunk，以及上传新的 PDF 文档。

## 测试

运行 RAG 摄取、检索和评估的端到端测试：

```bash
python test_pipeline_e2e.py
```

该测试会重建当前配置指向的 Chroma collection，建议在开发或测试环境中运行。

也可以进行 Python 语法检查：

```bash
python -m compileall app.py src test_pipeline_e2e.py evaluate_test.py
```

## 配置说明

### RAG 与视觉模型

在 `config/rag.yaml` 中可以调整：

- 文档分块规则和重叠长度
- Embedding 模型及批大小
- Chroma collection 名称和检索 Top-K
- 缺陷置信度分界
- 视觉 LLM 是否启用、主提供商及 Ollama 模型名

视觉模型适配默认关闭，可配置 Gemini 或本地 Ollama `llava`。当前适配模块尚未接入 `QualityInspectionAgent` 的检测主流程。

### 数据与密钥安全

- `.env`、模型权重、原始数据集、生成报告和可视化输出已在 `.gitignore` 中排除
- 请勿将 API Key 或受限标准文档提交到公开仓库
- 模型权重和知识库文件需由使用者自行准备

## 当前状态

- [x] YOLO11 训练与推理流程
- [x] Chroma 向量知识库
- [x] PDF 文档摄取与内容去重
- [x] 基于置信度的检索查询分流
- [x] 带知识来源引用的质检报告
- [x] Gradio 三标签页界面
- [x] 检索质量评估与历史记录
- [x] RAG 端到端集成测试
- [ ] 将视觉 LLM 接入检测主流程
- [ ] 完善自动化测试隔离与 CI
- [ ] 容器化和生产部署

## 许可证

本项目计划采用 MIT License；正式使用或分发前，请在仓库中补充 `LICENSE` 文件。
