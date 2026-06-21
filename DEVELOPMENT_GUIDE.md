# 20天开发计划

## Week 1: YOLO基础与微调 (Day 1-7)

### Day 1-2: 环境搭建与快速上手

**任务清单:**
- [x] 创建项目结构
- [ ] 安装依赖环境
- [ ] 测试YOLO基本功能
- [ ] 验证GPU可用性

**操作步骤:**

```bash
# 1. 创建虚拟环境
cd PCB-Defect-Detection-Agent
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 2. 安装依赖
pip install -r requirements.txt

# 3. 测试YOLO
python -c "from ultralytics import YOLO; model = YOLO('yolov8n.pt'); print('YOLO安装成功')"

# 4. 验证GPU
python -c "import torch; print(f'CUDA可用: {torch.cuda.is_available()}')"
```

**学习资源:**
- YOLOv8官方文档: https://docs.ultralytics.com
- 快速教程: 30分钟上手YOLO

---

### Day 3-5: 数据集准备与微调

**任务清单:**
- [ ] 下载PCB缺陷数据集
- [ ] 准备数据集配置文件
- [ ] 开始YOLO微调训练
- [ ] 评估模型性能

**操作步骤:**

```bash
# 1. 下载数据集
python src/utils/download_dataset.py

# 2. 创建数据集配置 (data/processed/dataset.yaml)
# 参考下方模板

# 3. 开始训练
python src/detection/train.py

# 4. 查看训练结果
# 结果保存在 runs/train/pcb_defect_detection/
```

**dataset.yaml 模板:**
```yaml
path: /d/AI Coding/PCB-Defect-Detection-Agent/data/raw/pcb-dataset
train: images/train
val: images/val
test: images/test

names:
  0: open
  1: short
  2: mousebite
  3: spur
  4: spurious_copper
  5: pinhole
```

---

### Day 6-7: 理解YOLO结构

**任务清单:**
- [ ] 阅读YOLOv8论文
- [ ] 可视化特征图
- [ ] 分析检测头输出
- [ ] 准备简历描述

**学习重点:**
- Backbone: CSPDarknet特征提取
- Neck: PANet多尺度特征融合
- Head: 检测头输出 (P3/P4/P5)

---

## Week 2: RAG系统 (Day 8-14)

### Day 8-10: 学习RAG基础

**任务清单:**
- [ ] 理解RAG原理
- [ ] 安装向量数据库
- [ ] 测试Sentence Transformers
- [ ] 构建知识库

**操作步骤:**

```bash
# 构建知识库
python src/rag/knowledge_base.py

# 测试检索
python -c "from src.rag.knowledge_base import RAGKnowledgeBase; kb = RAGKnowledgeBase(); kb.build(); print(kb.retrieve('电路断开'))"
```

---

### Day 11-14: 集成YOLO + RAG

**任务清单:**
- [ ] 整合检测和检索模块
- [ ] 测试端到端流程
- [ ] 优化检索效果

---

## Week 3: LLM Agent + 整合 (Day 15-20)

### Day 15-17: LLM集成

**任务清单:**
- [ ] 配置API密钥
- [ ] 测试LLM调用
- [ ] 优化Prompt
- [ ] 生成报告

**操作步骤:**

```bash
# 1. 配置环境变量
cp .env.example .env
# 编辑.env，填入API密钥

# 2. 测试LLM
python -c "from src.agent.inspector import SimpleLLMClient; client = SimpleLLMClient(); print(client.generate('你好'))"
```

---

### Day 18-19: 构建完整Agent

**任务清单:**
- [ ] 整合所有模块
- [ ] 测试完整流程
- [ ] 优化性能

---

### Day 20: 界面与文档

**任务清单:**
- [ ] 运行Gradio界面
- [ ] 准备演示案例
- [ ] 完善README
- [ ] 准备简历描述

**操作步骤:**

```bash
# 启动Web界面
python app.py

# 访问 http://localhost:7860
```

---

## 常见问题

### Q1: 显存不足怎么办？
```python
# 减小batch size
batch_size: 8  # 从16改为8

# 或使用更小的模型
model: yolov8n.pt  # 最小的模型
```

### Q2: 训练太慢？
- 使用云GPU (AutoDL推荐)
- 减少epochs (50 → 30)
- 使用更小的图像尺寸 (640 → 512)

### Q3: API调用失败？
- 检查API密钥是否正确
- 检查网络连接
- 尝试使用国内大模型API (Qwen/GLM)

---

## 检查点

**Week 1结束时应该有:**
- ✅ YOLO模型训练完成
- ✅ mAP50 > 70%
- ✅ 能够推理单张图像

**Week 2结束时应该有:**
- ✅ RAG知识库构建完成
- ✅ 能够检索相关知识

**Week 3结束时应该有:**
- ✅ 完整的Agent系统
- ✅ Gradio界面可用
- ✅ 能生成质检报告

---

## 下一步

现在开始 **Day 1-2** 的任务：

```bash
# 1. 激活虚拟环境
cd PCB-Defect-Detection-Agent
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 2. 安装依赖
pip install -r requirements.txt

# 3. 验证安装
python -c "from ultralytics import YOLO; import torch; print(f'YOLO: OK, CUDA: {torch.cuda.is_available()}')"
```

遇到问题随时问我！
