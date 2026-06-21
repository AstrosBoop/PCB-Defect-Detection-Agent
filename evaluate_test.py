"""
在测试集上评估模型性能
"""
from ultralytics import YOLO

if __name__ == '__main__':
    # 加载训练好的模型
    model = YOLO("data/models/best.pt")

    # 在测试集上评估
    results = model.val(
        data="data/raw/data.yaml",
        split="test",
        batch=16,
        imgsz=640
    )

    # 打印关键指标
    print("\n" + "="*50)
    print("测试集评估结果:")
    print("="*50)
    print(f"mAP50: {results.box.map50:.4f}")
    print(f"mAP50-95: {results.box.map:.4f}")
    print(f"精确率 (Precision): {results.box.mp:.4f}")
    print(f"召回率 (Recall): {results.box.mr:.4f}")
    print("="*50)
