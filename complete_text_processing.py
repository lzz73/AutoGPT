#!/usr/bin/env python3
"""
完整的弯曲文本检测和矫正系统
整合了检测算法和矫正算法，实现端到端处理
"""

import os
import sys
import cv2
import numpy as np
import argparse
from typing import List, Tuple, Optional
import time

# 导入我们的模块
from curve_text_rectifier import AutoRectifier
from curve_text_detector import CurveTextDetector, TextDetectionPipeline, create_test_image


class CompleteTextProcessor:
    """
    完整的文本处理系统
    包含检测、矫正、拼接等功能
    """
    
    def __init__(self, detector_model_path: Optional[str] = None, use_advanced_detection: bool = True):
        """
        初始化处理器
        Args:
            detector_model_path: 检测模型路径（可选）
            use_advanced_detection: 是否使用高级检测方法
        """
        self.detector = CurveTextDetector(detector_model_path)
        self.rectifier = AutoRectifier()
        self.use_advanced_detection = use_advanced_detection
        
    def process_single_image(self, image_path: str, output_dir: str = "output", 
                           mode: str = 'calibration') -> Tuple[List[np.ndarray], np.ndarray, List[List[int]]]:
        """
        处理单张图像
        Args:
            image_path: 输入图像路径
            output_dir: 输出目录
            mode: 矫正模式 ('calibration' 或 'homography')
        Returns:
            Tuple: (矫正后的文本图像列表, 可视化结果, 检测到的坐标点)
        """
        print(f"正在处理图像: {image_path}")
        
        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图像: {image_path}")
        
        print(f"图像尺寸: {image.shape}")
        
        # 检测文本
        print("正在检测文本...")
        start_time = time.time()
        
        if self.use_advanced_detection:
            detected_points = self.detector.detect_curved_text_advanced(image)
        else:
            detected_points = self.detector.detect(image)
        
        detection_time = time.time() - start_time
        print(f"检测完成，耗时: {detection_time:.2f}秒")
        
        if not detected_points:
            print("未检测到文本区域")
            return [], image, []
        
        print(f"检测到 {len(detected_points)} 个文本区域")
        
        # 显示检测结果
        self._visualize_detections(image, detected_points, "detection_result.jpg")
        
        # 矫正文本
        print("正在矫正文本...")
        start_time = time.time()
        
        rectified_images, visualized_image = self.rectifier.run(
            image, 
            detected_points,
            interpolation=cv2.INTER_LINEAR,
            ratio_width=1.0,
            ratio_height=1.0,
            loss_thresh=5.0,
            mode=mode
        )
        
        rectification_time = time.time() - start_time
        print(f"矫正完成，耗时: {rectification_time:.2f}秒")
        
        # 保存结果
        self._save_results(rectified_images, visualized_image, output_dir)
        
        # 拼接文本
        if rectified_images:
            stitched_image = self._stitch_texts(rectified_images)
            stitched_path = os.path.join(output_dir, "stitched_texts.jpg")
            cv2.imwrite(stitched_path, stitched_image)
            print(f"保存拼接结果: {stitched_path}")
        
        return rectified_images, visualized_image, detected_points
    
    def process_batch_images(self, image_dir: str, output_dir: str = "batch_output", 
                           mode: str = 'calibration') -> None:
        """
        批量处理图像
        Args:
            image_dir: 输入图像目录
            output_dir: 输出目录
            mode: 矫正模式
        """
        # 支持的图像格式
        supported_formats = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        
        # 获取所有图像文件
        image_files = []
        for file in os.listdir(image_dir):
            if any(file.lower().endswith(fmt) for fmt in supported_formats):
                image_files.append(os.path.join(image_dir, file))
        
        if not image_files:
            print(f"在目录 {image_dir} 中未找到支持的图像文件")
            return
        
        print(f"找到 {len(image_files)} 个图像文件")
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 处理每个图像
        for i, image_path in enumerate(image_files):
            print(f"\n处理图像 {i+1}/{len(image_files)}: {os.path.basename(image_path)}")
            
            try:
                # 为每个图像创建子目录
                image_name = os.path.splitext(os.path.basename(image_path))[0]
                image_output_dir = os.path.join(output_dir, image_name)
                os.makedirs(image_output_dir, exist_ok=True)
                
                # 处理图像
                rectified_images, visualized_image, detected_points = self.process_single_image(
                    image_path, image_output_dir, mode
                )
                
                print(f"图像 {os.path.basename(image_path)} 处理完成")
                
            except Exception as e:
                print(f"处理图像 {image_path} 时出错: {e}")
                continue
    
    def _visualize_detections(self, image: np.ndarray, detected_points: List[List[int]], 
                            output_path: str) -> None:
        """可视化检测结果"""
        vis_image = image.copy()
        
        for i, points in enumerate(detected_points):
            # 绘制多边形
            pts = np.array(points).reshape(-1, 2).astype(np.int32)
            cv2.drawContours(vis_image, [pts], -1, (0, 255, 0), 2)
            
            # 绘制顶点
            for j, point in enumerate(pts):
                color = (255, 0, 0) if j == 0 else (0, 0, 255)
                cv2.circle(vis_image, tuple(point), 3, color, -1)
            
            # 添加编号
            center = np.mean(pts, axis=0).astype(int)
            cv2.putText(vis_image, str(i+1), tuple(center), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        cv2.imwrite(output_path, vis_image)
        print(f"保存检测可视化: {output_path}")
    
    def _save_results(self, rectified_images: List[np.ndarray], 
                     visualized_image: np.ndarray, output_dir: str) -> None:
        """保存处理结果"""
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存矫正后的文本图像
        for i, rectified_img in enumerate(rectified_images):
            output_path = os.path.join(output_dir, f"rectified_text_{i+1}.jpg")
            cv2.imwrite(output_path, rectified_img)
            print(f"保存矫正文本 {i+1}: {output_path}")
        
        # 保存可视化结果
        vis_path = os.path.join(output_dir, "detection_visualization.jpg")
        cv2.imwrite(vis_path, visualized_image)
        print(f"保存检测可视化: {vis_path}")
    
    def _stitch_texts(self, text_images: List[np.ndarray]) -> np.ndarray:
        """拼接多个文本图像"""
        if not text_images:
            return np.array([])
        
        # 计算拼接后的图像尺寸
        max_height = max(img.shape[0] for img in text_images)
        total_width = sum(img.shape[1] for img in text_images)
        
        # 创建拼接图像
        stitched = np.zeros((max_height, total_width, 3), dtype=np.uint8)
        
        x_offset = 0
        for img in text_images:
            h, w = img.shape[:2]
            stitched[:h, x_offset:x_offset+w] = img
            x_offset += w
        
        return stitched
    
    def create_demo_image(self, output_path: str = "demo_seal.jpg") -> str:
        """创建演示图像"""
        print("创建演示图像...")
        demo_image = create_test_image()
        cv2.imwrite(output_path, demo_image)
        print(f"演示图像已保存: {output_path}")
        return output_path


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="弯曲文本检测和矫正系统")
    parser.add_argument("--input", "-i", type=str, help="输入图像路径或目录")
    parser.add_argument("--output", "-o", type=str, default="output", help="输出目录")
    parser.add_argument("--mode", "-m", type=str, choices=['calibration', 'homography'], 
                       default='calibration', help="矫正模式")
    parser.add_argument("--model", type=str, help="检测模型路径")
    parser.add_argument("--demo", action="store_true", help="创建演示图像")
    parser.add_argument("--batch", action="store_true", help="批量处理模式")
    parser.add_argument("--simple", action="store_true", help="使用简单检测方法")
    
    args = parser.parse_args()
    
    # 创建处理器
    processor = CompleteTextProcessor(
        detector_model_path=args.model,
        use_advanced_detection=not args.simple
    )
    
    if args.demo:
        # 创建演示图像
        demo_path = processor.create_demo_image()
        print(f"演示图像已创建: {demo_path}")
        
        # 处理演示图像
        print("\n处理演示图像...")
        rectified_images, visualized_image, detected_points = processor.process_single_image(
            demo_path, "demo_output", args.mode
        )
        
        print(f"演示处理完成！共检测到 {len(detected_points)} 个文本区域")
        return
    
    if not args.input:
        print("请提供输入图像路径或使用 --demo 创建演示图像")
        return
    
    if not os.path.exists(args.input):
        print(f"输入路径不存在: {args.input}")
        return
    
    if args.batch or os.path.isdir(args.input):
        # 批量处理
        print("批量处理模式")
        processor.process_batch_images(args.input, args.output, args.mode)
    else:
        # 单图像处理
        print("单图像处理模式")
        try:
            rectified_images, visualized_image, detected_points = processor.process_single_image(
                args.input, args.output, args.mode
            )
            print(f"处理完成！共检测到 {len(detected_points)} 个文本区域")
        except Exception as e:
            print(f"处理失败: {e}")


if __name__ == "__main__":
    main()