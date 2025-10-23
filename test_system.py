#!/usr/bin/env python3
"""
测试弯曲文本检测和矫正系统
"""

import cv2
import numpy as np
import os
from curve_text_rectifier import AutoRectifier
from curve_text_detector import CurveTextDetector, create_test_image

def test_detection_and_rectification():
    """测试检测和矫正功能"""
    print("=== 弯曲文本检测和矫正系统测试 ===\n")
    
    # 1. 创建测试图像
    print("1. 创建测试图像...")
    test_image = create_test_image()
    cv2.imwrite("test_seal.jpg", test_image)
    print("测试图像已保存: test_seal.jpg")
    
    # 2. 初始化检测器
    print("\n2. 初始化检测器...")
    detector = CurveTextDetector()
    print("检测器初始化完成")
    
    # 3. 检测文本
    print("\n3. 检测文本...")
    detected_points = detector.detect_curved_text_advanced(test_image)
    print(f"检测到 {len(detected_points)} 个文本区域")
    
    if detected_points:
        for i, points in enumerate(detected_points):
            print(f"  区域 {i+1}: {len(points)//2} 个点")
            print(f"    坐标: {points}")
    
    # 4. 初始化矫正器
    print("\n4. 初始化矫正器...")
    rectifier = AutoRectifier()
    print("矫正器初始化完成")
    
    # 5. 矫正文本
    if detected_points:
        print("\n5. 矫正文本...")
        try:
            rectified_images, visualized_image = rectifier.run(
                test_image, 
                detected_points,
                interpolation=cv2.INTER_LINEAR,
                ratio_width=1.0,
                ratio_height=1.0,
                loss_thresh=5.0,
                mode='calibration'
            )
            print(f"成功矫正 {len(rectified_images)} 个文本区域")
            
            # 保存结果
            os.makedirs("test_output", exist_ok=True)
            
            # 保存矫正后的文本图像
            for i, rectified_img in enumerate(rectified_images):
                output_path = f"test_output/rectified_text_{i+1}.jpg"
                cv2.imwrite(output_path, rectified_img)
                print(f"  保存矫正文本 {i+1}: {output_path}")
            
            # 保存可视化结果
            vis_path = "test_output/detection_visualization.jpg"
            cv2.imwrite(vis_path, visualized_image)
            print(f"  保存检测可视化: {vis_path}")
            
            # 拼接所有矫正后的文本
            if len(rectified_images) > 1:
                stitched_image = stitch_texts(rectified_images)
                stitched_path = "test_output/stitched_texts.jpg"
                cv2.imwrite(stitched_path, stitched_image)
                print(f"  保存拼接结果: {stitched_path}")
            
        except Exception as e:
            print(f"矫正过程中出错: {e}")
    else:
        print("未检测到文本，跳过矫正步骤")
    
    print("\n=== 测试完成 ===")

def stitch_texts(text_images):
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

def test_with_custom_image(image_path):
    """使用自定义图像测试"""
    print(f"\n=== 使用自定义图像测试: {image_path} ===")
    
    # 读取图像
    image = cv2.imread(image_path)
    if image is None:
        print(f"无法读取图像: {image_path}")
        return
    
    print(f"图像尺寸: {image.shape}")
    
    # 初始化检测器和矫正器
    detector = CurveTextDetector()
    rectifier = AutoRectifier()
    
    # 检测文本
    print("检测文本...")
    detected_points = detector.detect_curved_text_advanced(image)
    print(f"检测到 {len(detected_points)} 个文本区域")
    
    if detected_points:
        # 矫正文本
        print("矫正文本...")
        try:
            rectified_images, visualized_image = rectifier.run(
                image, 
                detected_points,
                interpolation=cv2.INTER_LINEAR,
                ratio_width=1.0,
                ratio_height=1.0,
                loss_thresh=5.0,
                mode='calibration'
            )
            
            # 保存结果
            output_dir = f"custom_output_{os.path.splitext(os.path.basename(image_path))[0]}"
            os.makedirs(output_dir, exist_ok=True)
            
            for i, rectified_img in enumerate(rectified_images):
                output_path = os.path.join(output_dir, f"rectified_text_{i+1}.jpg")
                cv2.imwrite(output_path, rectified_img)
                print(f"保存矫正文本 {i+1}: {output_path}")
            
            vis_path = os.path.join(output_dir, "detection_visualization.jpg")
            cv2.imwrite(vis_path, visualized_image)
            print(f"保存检测可视化: {vis_path}")
            
            if len(rectified_images) > 1:
                stitched_image = stitch_texts(rectified_images)
                stitched_path = os.path.join(output_dir, "stitched_texts.jpg")
                cv2.imwrite(stitched_path, stitched_image)
                print(f"保存拼接结果: {stitched_path}")
            
        except Exception as e:
            print(f"矫正过程中出错: {e}")
    else:
        print("未检测到文本区域")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        # 使用命令行参数指定的图像
        image_path = sys.argv[1]
        test_with_custom_image(image_path)
    else:
        # 使用默认测试
        test_detection_and_rectification()