"""
TaniCare - Palm Tree Detector Module
Object-Oriented Implementation of YOLO Palm Tree Detection
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from typing import List, Dict, Tuple, Optional
import cv2

# Fix for PyTorch 2.6+ weights_only loading issue
# Must be done before importing torch or ultralytics
import os
os.environ.setdefault('TORCH_FORCE_WEIGHTS_ONLY_LOAD', '0')

import torch
import warnings

# Suppress PyTorch 2.6 weights_only warnings
warnings.filterwarnings('ignore', message='.*weights_only.*')

# Additional patch for torch.load to ensure weights_only=False
import functools

_original_torch_load = torch.load

@functools.wraps(_original_torch_load)
def _patched_torch_load(f, map_location=None, pickle_module=None, **kwargs):
    """Patched torch.load that forces weights_only=False for Ultralytics compatibility"""
    # Remove weights_only from kwargs if it exists and set to False
    kwargs.pop('weights_only', None)
    try:
        # Try with weights_only=False for PyTorch 2.6+
        return _original_torch_load(f, map_location=map_location, 
                                   pickle_module=pickle_module, 
                                   weights_only=False, **kwargs)
    except TypeError:
        # Fallback for older PyTorch versions without weights_only parameter
        return _original_torch_load(f, map_location=map_location, 
                                   pickle_module=pickle_module, **kwargs)

torch.load = _patched_torch_load

from ultralytics import YOLO


class Detection:
    """Class representing a single palm tree detection"""
    
    def __init__(self, center_x: float, center_y: float, radius: float,
                 box: List[float], class_id: int, score: float, class_name: str):
        self.center_x = center_x
        self.center_y = center_y
        self.radius = radius
        self.box = box  # [ymin, xmin, ymax, xmax] normalized
        self.class_id = class_id
        self.score = score
        self.class_name = class_name
    
    def to_dict(self) -> Dict:
        """Convert detection to dictionary"""
        return {
            'center_x': float(self.center_x),
            'center_y': float(self.center_y),
            'radius': float(self.radius),
            'box': [float(x) for x in self.box],
            'class_id': int(self.class_id),
            'score': float(self.score),
            'class_name': self.class_name
        }
    
    def __repr__(self) -> str:
        return (f"Detection(class={self.class_name}, score={self.score:.3f}, "
                f"pos=({int(self.center_x)}, {int(self.center_y)}), "
                f"radius={int(self.radius)})")


class PalmTreeDetector:
    """Main detector class for palm tree detection using YOLO"""
    
    def __init__(self, model_path: str, default_conf: float = 0.25, 
                 default_iou: float = 0.45):
        """
        Initialize Palm Tree Detector
        
        Args:
            model_path: Path to YOLO model (best.pt)
            default_conf: Default confidence threshold
            default_iou: Default IoU threshold for NMS
        """
        self.model_path = model_path
        self.default_conf = default_conf
        self.default_iou = default_iou
        self.model = None
        self.current_image = None
        
        self._load_model()
    
    def _load_model(self) -> None:
        """Load YOLO model"""
        try:
            print(f"📦 Loading YOLO model from: {self.model_path}")
            self.model = YOLO(self.model_path)
            print("✅ Model loaded successfully!")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise
    
    def detect(self, image_path: str, conf_threshold: Optional[float] = None,
               iou_threshold: Optional[float] = None) -> Dict:
        """
        Detect palm trees in an image
        
        Args:
            image_path: Path to image file
            conf_threshold: Confidence threshold (0.0 - 1.0)
            iou_threshold: IoU threshold for NMS (0.0 - 1.0)
        
        Returns:
            Dictionary containing detections and metadata
        """
        # Use defaults if not provided
        conf = conf_threshold if conf_threshold is not None else self.default_conf
        iou = iou_threshold if iou_threshold is not None else self.default_iou
        
        # Load image
        self.current_image = Image.open(image_path).convert('RGB')
        width, height = self.current_image.size
        
        # Perform inference
        print(f"🔍 Detecting with conf={conf}, iou={iou}")
        results = self.model.predict(
            source=image_path,
            conf=conf,
            iou=iou,
            max_det=10000,  # Increase max detections from default 300 to 10000
            verbose=False
        )
        
        # Parse detections
        detections = []
        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            
            for i in range(len(boxes)):
                # Extract box information
                xyxy = boxes.xyxy[i].cpu().numpy()
                confidence = float(boxes.conf[i].cpu().numpy())
                cls = int(boxes.cls[i].cpu().numpy())
                
                # Calculate center and radius
                x1, y1, x2, y2 = xyxy
                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2
                
                box_width = x2 - x1
                box_height = y2 - y1
                radius = (box_width + box_height) / 4
                
                # Create Detection object
                detection = Detection(
                    center_x=center_x,
                    center_y=center_y,
                    radius=radius,
                    box=[y1/height, x1/width, y2/height, x2/width],
                    class_id=cls,
                    score=confidence,
                    class_name=self.model.names[cls] if cls in self.model.names else f"class_{cls}"
                )
                detections.append(detection)
        
        print(f"🌴 Found {len(detections)} palm trees")
        
        return {
            'detections': [d.to_dict() for d in detections],
            'detection_objects': detections,
            'total_trees': len(detections),
            'image_size': {'width': width, 'height': height},
            'parameters': {'confidence': conf, 'iou': iou}
        }
    
    def draw_circles(self, detections: List[Dict], 
                     circle_color: Tuple[int, int, int] = (100, 200, 100),
                     circle_width: int = 2,
                     dot_color: Tuple[int, int, int] = (255, 0, 0),
                     dot_radius: int = 3,
                     show_labels: bool = True,
                     max_radius: int = 15) -> Image.Image:
        """
        Draw circles on detected palm trees
        
        Args:
            detections: List of detection dictionaries
            circle_color: RGB color for circles
            circle_width: Width of circle outline
            dot_color: RGB color for center dot
            dot_radius: Radius of center dot
            show_labels: Whether to show labels
            max_radius: Maximum radius for circles in pixels (default: 15)
        
        Returns:
            PIL Image with circles drawn
        """
        if self.current_image is None:
            raise ValueError("No image loaded. Run detect() first.")
        
        # Create a copy of the image
        image = self.current_image.copy()
        draw = ImageDraw.Draw(image)
        
        # Try to load font
        try:
            font = ImageFont.truetype("arial.ttf", 14)
            small_font = ImageFont.truetype("arial.ttf", 10)
        except:
            font = ImageFont.load_default()
            small_font = ImageFont.load_default()
        
        # Draw each detection
        for i, det in enumerate(detections, 1):
            center_x = det['center_x']
            center_y = det['center_y']
            radius = det['radius']
            score = det['score']
            
            # Apply maximum radius limit
            radius = min(radius, max_radius)
            
            # Draw circle
            left = center_x - radius
            top = center_y - radius
            right = center_x + radius
            bottom = center_y + radius
            
            draw.ellipse(
                [(left, top), (right, bottom)],
                outline=circle_color,
                width=circle_width
            )
            
            # Draw center dot
            draw.ellipse(
                [(center_x - dot_radius, center_y - dot_radius),
                 (center_x + dot_radius, center_y + dot_radius)],
                fill=dot_color,
                outline=dot_color
            )
            
            # Draw label if enabled
            if show_labels:
                label = f"#{i}"
                bbox = draw.textbbox((0, 0), label, font=small_font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]
                
                text_x = center_x - text_width / 2
                text_y = top - text_height - 8
                if text_y < 0:
                    text_y = bottom + 5
                
                draw.text((text_x, text_y), label, fill=(50, 50, 50), font=small_font)
        
        return image
    
    def get_statistics(self, detections: List[Dict]) -> Dict:
        """
        Calculate statistics from detections
        
        Args:
            detections: List of detection dictionaries
        
        Returns:
            Dictionary containing statistics
        """
        if not detections:
            return {
                'total': 0,
                'avg_confidence': 0.0,
                'min_confidence': 0.0,
                'max_confidence': 0.0
            }
        
        scores = [d['score'] for d in detections]
        
        return {
            'total': len(detections),
            'avg_confidence': np.mean(scores),
            'min_confidence': np.min(scores),
            'max_confidence': np.max(scores),
            'confidence_distribution': {
                'high (>0.7)': sum(1 for s in scores if s > 0.7),
                'medium (0.4-0.7)': sum(1 for s in scores if 0.4 <= s <= 0.7),
                'low (<0.4)': sum(1 for s in scores if s < 0.4)
            }
        }


# Example usage for command line
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python palm_detector.py <model_path> <image_path> [conf] [iou]")
        sys.exit(1)
    
    model_path = sys.argv[1]
    image_path = sys.argv[2]
    conf = float(sys.argv[3]) if len(sys.argv) > 3 else 0.25
    iou = float(sys.argv[4]) if len(sys.argv) > 4 else 0.45
    
    # Initialize detector
    detector = PalmTreeDetector(model_path)
    
    # Detect
    result = detector.detect(image_path, conf_threshold=conf, iou_threshold=iou)
    
    # Print results
    print(f"\n{'='*80}")
    print(f"🌴 Detection Results")
    print(f"{'='*80}")
    print(f"Total Trees: {result['total_trees']}")
    
    for i, det in enumerate(result['detection_objects'], 1):
        print(f"  #{i}: {det}")
    
    # Get statistics
    stats = detector.get_statistics(result['detections'])
    print(f"\n📊 Statistics:")
    print(f"  Average Confidence: {stats['avg_confidence']:.3f}")
    print(f"  Confidence Range: {stats['min_confidence']:.3f} - {stats['max_confidence']:.3f}")
    
    # Draw and save result
    result_image = detector.draw_circles(result['detections'])
    output_path = image_path.replace('.', '_result.')
    result_image.save(output_path)
    print(f"\n✅ Result saved to: {output_path}")
