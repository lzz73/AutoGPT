import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import math
from typing import List, Tuple, Optional
import warnings
warnings.filterwarnings("ignore")

class CurveTextDetector:
    """
    弯曲文本检测器，基于改进的EAST算法
    输出格式：[x1,y1,x2,y2,x3,y3,...] 顺时针顺序的多边形坐标点
    """
    
    def __init__(self, model_path: Optional[str] = None, device: str = 'cpu'):
        self.device = device
        self.input_size = (512, 512)  # 输入图像尺寸
        self.score_threshold = 0.5
        self.nms_threshold = 0.3
        self.min_area = 100
        
        # 如果没有提供预训练模型，使用简化的检测方法
        self.use_simple_detection = model_path is None
        if not self.use_simple_detection:
            self.model = self._load_model(model_path)
        else:
            print("使用简化检测方法（基于传统CV）")
    
    def _load_model(self, model_path: str):
        """加载预训练模型"""
        try:
            model = CurveTextNet()
            model.load_state_dict(torch.load(model_path, map_location=self.device))
            model.to(self.device)
            model.eval()
            return model
        except Exception as e:
            print(f"模型加载失败，使用简化检测方法: {e}")
            self.use_simple_detection = True
            return None
    
    def detect(self, image: np.ndarray) -> List[List[int]]:
        """
        检测图像中的弯曲文本
        Args:
            image: 输入图像 (BGR格式)
        Returns:
            List[List[int]]: 检测到的文本区域坐标点列表
        """
        if self.use_simple_detection:
            return self._simple_detection(image)
        else:
            return self._deep_learning_detection(image)
    
    def _simple_detection(self, image: np.ndarray) -> List[List[int]]:
        """
        基于传统计算机视觉的简化检测方法
        适用于印章等简单场景
        """
        # 转换为灰度图
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 高斯模糊
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # 自适应阈值
        thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                     cv2.THRESH_BINARY, 11, 2)
        
        # 形态学操作
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        # 查找轮廓
        contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detected_texts = []
        
        for contour in contours:
            # 计算轮廓面积
            area = cv2.contourArea(contour)
            if area < self.min_area:
                continue
            
            # 获取轮廓的边界框
            rect = cv2.minAreaRect(contour)
            box = cv2.boxPoints(rect)
            box = np.int0(box)
            
            # 转换为所需的格式 [x1,y1,x2,y2,x3,y3,x4,y4]
            points = []
            for point in box:
                points.extend([int(point[0]), int(point[1])])
            
            # 确保是顺时针顺序
            points = self._ensure_clockwise_order(points)
            detected_texts.append(points)
        
        return detected_texts
    
    def _deep_learning_detection(self, image: np.ndarray) -> List[List[int]]:
        """
        基于深度学习的检测方法
        """
        # 预处理图像
        input_tensor = self._preprocess_image(image)
        
        with torch.no_grad():
            # 模型推理
            outputs = self.model(input_tensor)
            
            # 后处理
            detections = self._postprocess(outputs, image.shape)
            
        return detections
    
    def _preprocess_image(self, image: np.ndarray) -> torch.Tensor:
        """预处理输入图像"""
        # 调整尺寸
        resized = cv2.resize(image, self.input_size)
        
        # 转换为RGB
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # 归一化
        normalized = rgb.astype(np.float32) / 255.0
        
        # 转换为tensor
        tensor = torch.from_numpy(normalized).permute(2, 0, 1).unsqueeze(0)
        
        return tensor.to(self.device)
    
    def _postprocess(self, outputs: torch.Tensor, original_shape: Tuple[int, int, int]) -> List[List[int]]:
        """后处理模型输出"""
        # 这里需要根据具体模型输出格式进行实现
        # 简化实现，返回空列表
        return []
    
    def _ensure_clockwise_order(self, points: List[int]) -> List[int]:
        """
        确保点按顺时针顺序排列
        输入: [x1,y1,x2,y2,x3,y3,x4,y4]
        输出: 按顺时针顺序排列的点
        """
        if len(points) != 8:
            return points
        
        # 重新组织为点列表
        pts = [(points[i], points[i+1]) for i in range(0, len(points), 2)]
        
        # 计算中心点
        center_x = sum(pt[0] for pt in pts) / len(pts)
        center_y = sum(pt[1] for pt in pts) / len(pts)
        
        # 按角度排序
        def angle_from_center(point):
            return math.atan2(point[1] - center_y, point[0] - center_x)
        
        pts.sort(key=angle_from_center)
        
        # 转换回列表格式
        result = []
        for pt in pts:
            result.extend([int(pt[0]), int(pt[1])])
        
        return result
    
    def detect_curved_text_advanced(self, image: np.ndarray) -> List[List[int]]:
        """
        高级弯曲文本检测方法
        专门针对印章等圆形文本优化
        """
        # 转换为灰度图
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 使用多种阈值方法
        methods = [
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C
        ]
        
        all_contours = []
        
        for method in methods:
            # 自适应阈值
            thresh = cv2.adaptiveThreshold(gray, 255, method, cv2.THRESH_BINARY, 11, 2)
            
            # 形态学操作
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
            
            # 查找轮廓
            contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            all_contours.extend(contours)
        
        # 去重和过滤
        filtered_contours = self._filter_contours(all_contours)
        
        detected_texts = []
        
        for contour in filtered_contours:
            # 尝试拟合椭圆（适合圆形文本）
            if len(contour) >= 5:
                ellipse = cv2.fitEllipse(contour)
                box = cv2.boxPoints(ellipse)
                box = np.int0(box)
            else:
                # 使用最小外接矩形
                rect = cv2.minAreaRect(contour)
                box = cv2.boxPoints(rect)
                box = np.int0(box)
            
            # 转换为所需格式
            points = []
            for point in box:
                points.extend([int(point[0]), int(point[1])])
            
            # 确保顺时针顺序
            points = self._ensure_clockwise_order(points)
            detected_texts.append(points)
        
        return detected_texts
    
    def _filter_contours(self, contours: List[np.ndarray]) -> List[np.ndarray]:
        """过滤轮廓"""
        filtered = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area:
                continue
            
            # 计算轮廓的宽高比
            rect = cv2.minAreaRect(contour)
            width, height = rect[1]
            aspect_ratio = max(width, height) / (min(width, height) + 1e-6)
            
            # 过滤掉过于细长的轮廓
            if aspect_ratio > 10:
                continue
            
            filtered.append(contour)
        
        return filtered


class CurveTextNet(nn.Module):
    """
    弯曲文本检测网络
    基于EAST架构改进
    """
    
    def __init__(self):
        super(CurveTextNet, self).__init__()
        
        # 特征提取网络（简化版VGG）
        self.conv1_1 = nn.Conv2d(3, 64, 3, padding=1)
        self.conv1_2 = nn.Conv2d(64, 64, 3, padding=1)
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.conv2_1 = nn.Conv2d(64, 128, 3, padding=1)
        self.conv2_2 = nn.Conv2d(128, 128, 3, padding=1)
        self.pool2 = nn.MaxPool2d(2, 2)
        
        self.conv3_1 = nn.Conv2d(128, 256, 3, padding=1)
        self.conv3_2 = nn.Conv2d(256, 256, 3, padding=1)
        self.conv3_3 = nn.Conv2d(256, 256, 3, padding=1)
        self.pool3 = nn.MaxPool2d(2, 2)
        
        self.conv4_1 = nn.Conv2d(256, 512, 3, padding=1)
        self.conv4_2 = nn.Conv2d(512, 512, 3, padding=1)
        self.conv4_3 = nn.Conv2d(512, 512, 3, padding=1)
        self.pool4 = nn.MaxPool2d(2, 2)
        
        self.conv5_1 = nn.Conv2d(512, 512, 3, padding=1)
        self.conv5_2 = nn.Conv2d(512, 512, 3, padding=1)
        self.conv5_3 = nn.Conv2d(512, 512, 3, padding=1)
        self.pool5 = nn.MaxPool2d(2, 2)
        
        # 特征融合
        self.fuse1 = nn.Conv2d(512, 128, 1)
        self.fuse2 = nn.Conv2d(256, 128, 1)
        self.fuse3 = nn.Conv2d(128, 128, 1)
        
        # 输出层
        self.score_map = nn.Conv2d(128, 1, 1)
        self.geo_map = nn.Conv2d(128, 8, 1)  # 4个顶点的坐标
        
    def forward(self, x):
        # 特征提取
        x = F.relu(self.conv1_1(x))
        x = F.relu(self.conv1_2(x))
        x = self.pool1(x)
        
        x = F.relu(self.conv2_1(x))
        x = F.relu(self.conv2_2(x))
        x = self.pool2(x)
        
        x = F.relu(self.conv3_1(x))
        x = F.relu(self.conv3_2(x))
        x = F.relu(self.conv3_3(x))
        x = self.pool3(x)
        
        x = F.relu(self.conv4_1(x))
        x = F.relu(self.conv4_2(x))
        x = F.relu(self.conv4_3(x))
        x = self.pool4(x)
        
        x = F.relu(self.conv5_1(x))
        x = F.relu(self.conv5_2(x))
        x = F.relu(self.conv5_3(x))
        x = self.pool5(x)
        
        # 特征融合（简化版）
        x = F.relu(self.fuse1(x))
        
        # 输出
        score = torch.sigmoid(self.score_map(x))
        geo = self.geo_map(x)
        
        return score, geo


class TextDetectionPipeline:
    """
    文本检测和矫正的完整流程
    """
    
    def __init__(self, detector_model_path: Optional[str] = None):
        self.detector = CurveTextDetector(detector_model_path)
        self.rectifier = AutoRectifier()
    
    def process_image(self, image_path: str, output_dir: str = "output") -> Tuple[List[np.ndarray], np.ndarray]:
        """
        处理单张图像
        Args:
            image_path: 输入图像路径
            output_dir: 输出目录
        Returns:
            Tuple[List[np.ndarray], np.ndarray]: (矫正后的文本图像列表, 可视化结果)
        """
        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图像: {image_path}")
        
        # 检测文本
        print("正在检测文本...")
        detected_points = self.detector.detect_curved_text_advanced(image)
        
        if not detected_points:
            print("未检测到文本")
            return [], image
        
        print(f"检测到 {len(detected_points)} 个文本区域")
        
        # 矫正文本
        print("正在矫正文本...")
        rectified_images, visualized_image = self.rectifier.run(
            image, 
            detected_points,
            interpolation=cv2.INTER_LINEAR,
            ratio_width=1.0,
            ratio_height=1.0,
            loss_thresh=5.0,
            mode='calibration'
        )
        
        # 保存结果
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存矫正后的文本图像
        for i, rectified_img in enumerate(rectified_images):
            output_path = os.path.join(output_dir, f"rectified_text_{i}.jpg")
            cv2.imwrite(output_path, rectified_img)
            print(f"保存矫正文本 {i+1}: {output_path}")
        
        # 保存可视化结果
        vis_path = os.path.join(output_dir, "detection_visualization.jpg")
        cv2.imwrite(vis_path, visualized_image)
        print(f"保存检测可视化: {vis_path}")
        
        # 拼接所有矫正后的文本
        if rectified_images:
            stitched_image = self._stitch_texts(rectified_images)
            stitched_path = os.path.join(output_dir, "stitched_texts.jpg")
            cv2.imwrite(stitched_path, stitched_image)
            print(f"保存拼接结果: {stitched_path}")
        
        return rectified_images, visualized_image
    
    def _stitch_texts(self, text_images: List[np.ndarray]) -> np.ndarray:
        """
        拼接多个文本图像
        """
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


def create_test_image():
    """
    创建测试图像（模拟印章）
    """
    # 创建白色背景
    img = np.ones((400, 400, 3), dtype=np.uint8) * 255
    
    # 绘制圆形边框
    cv2.circle(img, (200, 200), 180, (0, 0, 0), 3)
    
    # 绘制弧形文本（模拟印章文字）
    font = cv2.FONT_HERSHEY_SIMPLEX
    text = "中华人民共和国"
    
    # 在圆形内绘制弧形文本
    for i, char in enumerate(text):
        angle = i * 30 - 90  # 从-90度开始
        x = int(200 + 120 * np.cos(np.radians(angle)))
        y = int(200 + 120 * np.sin(np.radians(angle)))
        
        # 旋转文本
        M = cv2.getRotationMatrix2D((x, y), angle, 1)
        rotated = cv2.warpAffine(img, M, (400, 400))
        
        cv2.putText(rotated, char, (x-10, y+10), font, 0.8, (0, 0, 0), 2)
        img = rotated
    
    return img


if __name__ == "__main__":
    # 创建测试图像
    print("创建测试图像...")
    test_image = create_test_image()
    cv2.imwrite("test_seal.jpg", test_image)
    
    # 创建检测和矫正管道
    pipeline = TextDetectionPipeline()
    
    # 处理图像
    print("开始处理图像...")
    rectified_images, visualized_image = pipeline.process_image("test_seal.jpg")
    
    print(f"处理完成！共矫正了 {len(rectified_images)} 个文本区域")