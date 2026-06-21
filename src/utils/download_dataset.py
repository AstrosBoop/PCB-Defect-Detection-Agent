"""
数据集下载脚本
支持从Roboflow下载PCB缺陷数据集
"""
import os
from pathlib import Path


def download_from_roboflow():
    """从Roboflow下载数据集"""
    try:
        from roboflow import Roboflow
    except ImportError:
        print("请先安装roboflow: pip install roboflow")
        return

    print("=" * 50)
    print("PCB缺陷数据集下载")
    print("=" * 50)

    # 获取API Key
    api_key = input("\n请输入你的Roboflow API Key: ").strip()
    if not api_key:
        print("未提供API Key，退出")
        return

    # 初始化Roboflow
    rf = Roboflow(api_key=api_key)

    # 这里需要替换为实际的workspace和project名称
    print("\n请访问 https://universe.roboflow.com")
    print("搜索 'PCB defect' 找到合适的数据集")
    print("然后获取workspace和project信息\n")

    workspace = input("输入workspace名称: ").strip()
    project_name = input("输入project名称: ").strip()
    version = input("输入版本号 (默认1): ").strip() or "1"

    try:
        # 下载数据集
        project = rf.workspace(workspace).project(project_name)
        dataset = project.version(int(version)).download("yolov8",
                                                         location="data/raw")

        print(f"\n✅ 数据集下载成功!")
        print(f"位置: data/raw/{project_name}-{version}")
        print("\n下一步: 运行训练脚本")
        print("python src/detection/train.py")

    except Exception as e:
        print(f"\n❌ 下载失败: {e}")


def download_from_kaggle():
    """从Kaggle下载数据集"""
    print("\n从Kaggle下载:")
    print("1. 安装kaggle: pip install kaggle")
    print("2. 配置API key: https://www.kaggle.com/settings")
    print("3. 搜索PCB缺陷数据集")
    print("4. 使用命令: kaggle datasets download -d <dataset-name>")


def manual_download_guide():
    """手动下载指南"""
    print("\n手动下载指南:")
    print("=" * 50)
    print("\n推荐数据集:")
    print("\n1. DeepPCB Dataset")
    print("   - 来源: GitHub")
    print("   - 链接: https://github.com/tangsanli5201/DeepPCB")
    print("   - 规模: 1500张图像，6类缺陷")

    print("\n2. PCB Defects (Roboflow)")
    print("   - 来源: Roboflow Universe")
    print("   - 链接: https://universe.roboflow.com")
    print("   - 搜索: 'PCB defect detection'")

    print("\n3. Kaggle PCB数据集")
    print("   - 来源: Kaggle")
    print("   - 链接: https://www.kaggle.com/datasets")
    print("   - 搜索: 'PCB defect'")

    print("\n下载后:")
    print("1. 将数据集解压到 data/raw/ 目录")
    print("2. 确保格式为YOLO格式 (images/ 和 labels/ 文件夹)")
    print("3. 创建 data/processed/dataset.yaml 配置文件")


if __name__ == "__main__":
    print("PCB缺陷数据集下载工具")
    print("=" * 50)
    print("\n选择下载方式:")
    print("1. Roboflow (推荐，已标注YOLO格式)")
    print("2. Kaggle")
    print("3. 手动下载指南")

    choice = input("\n请选择 (1/2/3): ").strip()

    if choice == "1":
        download_from_roboflow()
    elif choice == "2":
        download_from_kaggle()
    elif choice == "3":
        manual_download_guide()
    else:
        print("无效选择")
