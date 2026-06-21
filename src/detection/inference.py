"""
YOLO模型推理脚本
"""
from ultralytics import YOLO
from pathlib import Path
import cv2
import numpy as np


class DefectDetector:
    """PCB缺陷检测器"""

    def __init__(self, model_path: str):
        """
        初始化检测器

        Args:
            model_path: YOLO模型路径
        """
        self.model = YOLO(model_path)
        self.class_names = self.model.names

    def detect(self, image_path: str, conf_threshold: float = 0.5):
        """
        检测图像中的缺陷

        Args:
            image_path: 图像路径
            conf_threshold: 置信度阈值

        Returns:
            检测结果列表
        """
        results = self.model(image_path, conf=conf_threshold)[0]

        detections = []
        for box in results.boxes:
            detection = {
                'class_id': int(box.cls[0]),
                'class_name': self.class_names[int(box.cls[0])],
                'confidence': float(box.conf[0]),
                'bbox': box.xyxy[0].cpu().numpy().tolist(),
            }
            detections.append(detection)

        return detections, results

    def visualize(self, image_path: str, detections, save_path: str = None):
        """
        可视化检测结果

        Args:
            image_path: 原始图像路径
            detections: 检测结果
            save_path: 保存路径
        """
        image = cv2.imread(image_path)

        for det in detections:
            x1, y1, x2, y2 = map(int, det['bbox'])
            label = f"{det['class_name']}: {det['confidence']:.2f}"

            # 绘制边界框
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(image, label, (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        if save_path:
            cv2.imwrite(save_path, image)

        return image


if __name__ == "__main__":
    # 测试代码
    detector = DefectDetector("data/models/best.pt")
    detections, _ = detector.detect("test_image.jpg")
    print(f"检测到 {len(detections)} 个缺陷")
