"""
YOLO模型训练脚本
"""
import os
from pathlib import Path
from ultralytics import YOLO
import yaml
import torch


def train_yolo(config_path: str = "D:\\AI Coding\\PCB-Defect-Detection-Agent\\configs\\yolo_config.yaml"):
    """
    训练YOLO模型

    Args:
        config_path: 配置文件路径
    """
    # 加载配置
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # 检查GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

    # 加载预训练模型
    model = YOLO(config['model']['pretrained'])

    # 训练
    results = model.train(
        data=config['data']['yaml_path'],
        epochs=config['training']['epochs'],
        imgsz=config['training']['img_size'],
        batch=config['training']['batch_size'],
        device=device,
        project=config['output']['project'],
        name=config['output']['name'],
        patience=config['training']['patience'],
        save=True,
        plots=True
    )

    # 评估
    metrics = model.val()
    print(f"\n训练完成!")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")

    return model, metrics


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str,
                       default="D:\\AI Coding\\PCB-Defect-Detection-Agent\\configs\\yolo_config.yaml",
                       help='配置文件路径')
    args = parser.parse_args()

    train_yolo(args.config)
