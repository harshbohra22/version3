import os
import cv2
import numpy as np
from PIL import Image
import torch
import clip_embedder

# Path to custom-trained YOLO weights
YOLO_WEIGHTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yolo_broad_parts.pt")
CATEGORIES = ["gasket", "oil_filter", "brake_pad", "air_filter", "spark_plug"]

class BroadPartDetector:
    def __init__(self):
        self.yolo_model = None
        self.has_yolo = False
        
        # Check if custom YOLO weights exist
        if os.path.exists(YOLO_WEIGHTS_PATH):
            try:
                from ultralytics import YOLO
                print(f"Loading custom YOLO weights from: {YOLO_WEIGHTS_PATH}...")
                self.yolo_model = YOLO(YOLO_WEIGHTS_PATH)
                self.has_yolo = True
                print("Custom YOLO model loaded successfully.")
            except Exception as e:
                print(f"Error loading custom YOLO model: {e}")

        if not self.has_yolo:
            print("==========================================================")
            print("INFO: Custom YOLO weights 'yolo_broad_parts.pt' not found.")
            print("Activating high-fidelity Zero-Shot Salient Object Detection + CLIP")
            print("classification to bootstrap the broad detection pipeline instantly!")
            print("==========================================================")

    def detect_parts(self, image_path, confidence_threshold=0.25):
        """
        Detects broad auto parts in an image.
        Returns a list of dicts: {
            "box": [xmin, ymin, xmax, ymax],
            "category": "gasket" | "oil_filter" | etc.,
            "confidence": float,
            "crop": PIL.Image.Image
        }
        """
        if self.has_yolo:
            return self._detect_with_yolo(image_path, confidence_threshold)
        else:
            return self._detect_with_zeroshot(image_path, confidence_threshold)

    def _detect_with_yolo(self, image_path, confidence_threshold):
        """Standard YOLO v8/v11 inference."""
        results = self.yolo_model(image_path, conf=confidence_threshold)
        detections = []
        
        img = Image.open(image_path).convert("RGB")
        img_width, img_height = img.size
        
        for r in results:
            boxes = r.boxes
            for box in boxes:
                # Get bounding box coordinates in xyxy format
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                # Get class ID and label
                cls_id = int(box.cls[0].cpu().numpy().item())
                conf = float(box.conf[0].cpu().numpy().item())
                
                # Retrieve YOLO class names mapping
                class_name = self.yolo_model.names.get(cls_id, "unknown")
                
                # Crop the bounding box area
                crop = img.crop((x1, y1, x2, y2))
                
                detections.append({
                    "box": [x1, y1, x2, y2],
                    "category": class_name,
                    "confidence": conf,
                    "crop": crop
                })
                
        return detections

    def _detect_with_zeroshot(self, image_path, confidence_threshold):
        """
        Premium Zero-Shot visual proposal generator using OpenCV Salient Region Contour
        detection and CLIP zero-shot classification to isolate objects.
        """
        # Load image with OpenCV for contour detection
        img_cv = cv2.imread(image_path)
        if img_cv is None:
            raise ValueError(f"Failed to read image at: {image_path}")
            
        img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        height, width, _ = img_cv.shape

        # Convert to grayscale and apply adaptive thresholding to find high contrast parts
        gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
        
        # Blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # OTSU thresholding + Canny Edge Detection to locate objects
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        edges = cv2.Canny(blurred, 30, 150)
        
        # Dilate edges to merge outlines
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        dilated = cv2.dilate(edges, kernel, iterations=2)
        
        # Find contours of shapes
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detections = []
        
        # Load CLIP text prompts for classification
        from transformers import CLIPProcessor, CLIPModel
        clip_model, clip_processor = clip_embedder.load_clip_model()
        device = clip_embedder.get_device()
        
        # Add a negative class to capture background noise
        text_prompts = [
            "a photo of an engine gasket auto part",
            "a photo of an oil filter cylinder auto part",
            "a photo of a brake pad friction plate auto part",
            "a photo of an engine air filter pleated panel",
            "a photo of a spark plug threaded auto part",
            "a photo of plain background table surface"
        ]
        
        # Process contours that are sufficiently large (to filter out noise)
        min_area = (width * height) * 0.005 # At least 0.5% of the image size
        
        # Fallback if no contours are found: treat the whole image as one proposal
        proposals = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < min_area:
                continue
                
            x, y, w, h = cv2.boundingRect(c)
            # Expand bounding box slightly for context
            padding = 10
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(width, x + w + padding)
            y2 = min(height, y + h + padding)
            
            proposals.append([x1, y1, x2, y2])

        # If zero bounding box proposals, add whole image as proposal
        if not proposals:
            proposals.append([0, 0, width, height])

        # Filter overlapping proposals (Non-Maximum Suppression-like behavior)
        proposals = self._nms_boxes(proposals, iou_threshold=0.5)

        for box in proposals:
            x1, y1, x2, y2 = box
            crop = pil_img.crop((x1, y1, x2, y2))
            
            # Predict category using CLIP zero-shot classification
            inputs = clip_processor(
                text=text_prompts,
                images=crop,
                return_tensors="pt",
                padding=True
            ).to(device)
            
            with torch.no_grad():
                outputs = clip_model(**inputs)
                logits_per_image = outputs.logits_per_image  # shape: (1, 6)
                probs = logits_per_image.softmax(dim=-1).cpu().numpy()[0]
                
            best_idx = int(np.argmax(probs))
            
            # If the prediction is not the negative class (index 5) and confidence is high
            if best_idx < 5 and probs[best_idx] >= confidence_threshold:
                detections.append({
                    "box": [x1, y1, x2, y2],
                    "category": CATEGORIES[best_idx],
                    "confidence": float(probs[best_idx]),
                    "crop": crop
                })
                
        # If still no detections, do a single classification of the entire image to guarantee a result
        if not detections:
            inputs = clip_processor(
                text=text_prompts[:5],
                images=pil_img,
                return_tensors="pt",
                padding=True
            ).to(device)
            with torch.no_grad():
                outputs = clip_model(**inputs)
                probs = outputs.logits_per_image.softmax(dim=-1).cpu().numpy()[0]
            best_idx = int(np.argmax(probs))
            detections.append({
                "box": [0, 0, width, height],
                "category": CATEGORIES[best_idx],
                "confidence": float(probs[best_idx]),
                "crop": pil_img
            })
            
        return detections

    def _nms_boxes(self, boxes, iou_threshold=0.5):
        """Simple Intersection over Union (IoU) box filtering."""
        if not boxes:
            return []
            
        # Sort boxes by area descending
        sorted_boxes = sorted(boxes, key=lambda b: (b[2]-b[0]) * (b[3]-b[1]), reverse=True)
        keep = []
        
        while sorted_boxes:
            current = sorted_boxes.pop(0)
            keep.append(current)
            
            filtered = []
            for b in sorted_boxes:
                # Intersection
                ix1 = max(current[0], b[0])
                iy1 = max(current[1], b[1])
                ix2 = min(current[2], b[2])
                iy2 = min(current[3], b[3])
                
                iw = max(0, ix2 - ix1)
                ih = max(0, iy2 - iy1)
                inter_area = iw * ih
                
                # Union
                area1 = (current[2]-current[0]) * (current[3]-current[1])
                area2 = (b[2]-b[0]) * (b[3]-b[1])
                union_area = area1 + area2 - inter_area
                
                iou = inter_area / union_area if union_area > 0 else 0
                
                if iou < iou_threshold:
                    filtered.append(b)
            sorted_boxes = filtered
            
        return keep

def train_yolo_script_template():
    """Generates instructions and code outline to run standard YOLOv8 fine-tuning."""
    return """
# To fine-tune a YOLOv8 model for your parts, run the following Python code:
from ultralytics import YOLO

# 1. Load a pre-trained detection model (recommended nano/medium for small datasets)
model = YOLO('yolov8n.pt') 

# 2. Train the model using your Roboflow/CVAT exported dataset.yaml configuration file
results = model.train(
    data='path/to/dataset.yaml', 
    epochs=100, 
    imgsz=640, 
    batch=16,
    device=0  # GPU device 0, or 'cpu'
)

# 3. Copy the output weights 'runs/detect/train/weights/best.pt' to this folder
# and rename it to 'yolo_broad_parts.pt'
"""

if __name__ == "__main__":
    detector = BroadPartDetector()
    print("BroadPartDetector initialized successfully.")
