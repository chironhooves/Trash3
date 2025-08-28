import cv2
import numpy as np
from keras.models import load_model
from PIL import Image, ImageOps
import time
from collections import deque, Counter
import threading
import queue
import multiprocessing as mp
import os

# Try YOLOv8 for fast object detection
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
    print("✅ YOLOv8 available for object detection")
except ImportError:
    YOLO_AVAILABLE = False
    print("⚠️ YOLOv8 not available. Install: pip install ultralytics")

class OptimizedLiveDetector:
    def __init__(self, keras_model_path="keras_Model.h5", labels_path="labels.txt"):
        """Initialize optimized live detection system"""
        print("🚀 Initializing Optimized Live Detection System...")
        
        # Load your trained Keras model (primary classifier)
        self.keras_model = load_model(keras_model_path, compile=False)
        self.keras_data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
        
        with open(labels_path, "r") as f:
            self.keras_labels = [line.strip() for line in f.readlines()]
        
        # Load YOLOv8 for fast object detection (optional)
        self.yolo_model = None
        if YOLO_AVAILABLE:
            try:
                # Use YOLOv8n (nano) for speed
                self.yolo_model = YOLO('yolov8n.pt')
                print("✅ YOLOv8 loaded for object detection")
            except Exception as e:
                print(f"⚠️ YOLOv8 loading failed: {e}")
        
        # Configuration for maximum performance
        self.confidence_threshold = 0.4
        self.processing_every_n_frames = 2  # Process every 2nd frame
        self.max_detections = 5  # Limit detections for speed
        
        # Performance optimization
        self.frame_buffer = queue.Queue(maxsize=2)  # Small buffer
        self.result_cache = {}
        self.cache_ttl = 5  # Cache results for 5 frames
        
        # Material classification (simplified for speed)
        self.material_mapping = {
            'organic': ['food', 'fruit', 'vegetable', 'organic', 'biological'],
            'paper': ['paper', 'cardboard', 'document', 'magazine'],
            'plastic': ['plastic', 'bottle', 'container', 'bag', 'wrapper'],
            'metal': ['metal', 'aluminum', 'can', 'tin'],
            'glass': ['glass', 'bottle', 'jar'],
            'electronic': ['electronic', 'battery', 'device'],
            'textile': ['clothes', 'fabric', 'cloth'],
            'clean': ['clean', 'empty', 'background', 'surface']
        }
        
        # Colors for visualization (optimized for speed)
        self.colors = {
            'organic': (0, 255, 0),      # Green - biodegradable
            'paper': (0, 150, 255),      # Blue - recyclable
            'plastic': (255, 0, 0),      # Red - non-biodegradable
            'metal': (128, 128, 128),    # Gray - recyclable
            'glass': (0, 100, 0),        # Dark green - recyclable
            'electronic': (255, 255, 0), # Yellow - special disposal
            'textile': (255, 0, 255),    # Magenta
            'clean': (255, 255, 255),    # White
            'unknown': (64, 64, 64)      # Dark gray
        }
        
        # Performance tracking
        self.fps_counter = deque(maxlen=30)
        self.detection_times = deque(maxlen=50)
        
        print("✅ Optimized Live Detector initialized successfully")
    
    def clean_class_name(self, class_name):
        """Clean Keras class names"""
        if len(class_name) > 2 and class_name[1] == ' ':
            return class_name[2:].strip().lower()
        return class_name.strip().lower()
    
    def fast_preprocess(self, image_region):
        """Ultra-fast preprocessing for Keras model"""
        try:
            # Resize directly with OpenCV (faster than PIL)
            resized = cv2.resize(image_region, (224, 224))
            
            # Convert BGR to RGB
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            
            # Normalize
            normalized = (rgb.astype(np.float32) / 127.5) - 1
            
            return normalized
        except Exception:
            return None
    
    def classify_material_fast(self, class_name):
        """Fast material classification"""
        class_lower = class_name.lower()
        
        for material, keywords in self.material_mapping.items():
            if any(keyword in class_lower for keyword in keywords):
                return material
        
        return 'unknown'
    
    def is_waste_fast(self, class_name, confidence):
        """Fast waste determination"""
        class_lower = class_name.lower()
        
        # Definite waste indicators
        waste_keywords = ['trash', 'garbage', 'waste', 'litter', 'bottle', 'can', 
                         'wrapper', 'bag', 'food', 'leftover']
        
        # Clean indicators
        clean_keywords = ['clean', 'empty', 'background', 'surface', 'floor', 'wall']
        
        if any(keyword in class_lower for keyword in waste_keywords):
            return True
        
        if any(keyword in class_lower for keyword in clean_keywords):
            return False
        
        # Use confidence for ambiguous cases
        return confidence > 0.6
    
    def keras_classify_region(self, region):
        """Fast Keras classification of image region"""
        processed = self.fast_preprocess(region)
        if processed is None:
            return "unknown", 0.0
        
        try:
            self.keras_data[0] = processed
            predictions = self.keras_model.predict(self.keras_data, verbose=0)
            
            index = np.argmax(predictions)
            confidence = float(predictions[0][index])
            class_name = self.clean_class_name(self.keras_labels[index])
            
            return class_name, confidence
        except Exception:
            return "unknown", 0.0
    
    def yolo_detect_objects(self, frame):
        """Use YOLO for fast object detection"""
        if not self.yolo_model:
            return []
        
        try:
            # Run YOLO detection
            results = self.yolo_model(frame, verbose=False, conf=0.3)
            
            detections = []
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Get bounding box
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        confidence = float(box.conf[0])
                        class_id = int(box.cls[0])
                        
                        # Get class name
                        class_name = result.names[class_id].lower()
                        
                        # Filter for relevant objects
                        relevant_classes = ['bottle', 'cup', 'bowl', 'banana', 'apple', 
                                          'sandwich', 'orange', 'broccoli', 'carrot', 
                                          'pizza', 'donut', 'cake', 'chair', 'dining table',
                                          'laptop', 'mouse', 'keyboard', 'cell phone',
                                          'book', 'scissors', 'teddy bear', 'toothbrush']
                        
                        if class_name in relevant_classes and confidence > 0.4:
                            detections.append({
                                'bbox': (x1, y1, x2, y2),
                                'class': class_name,
                                'confidence': confidence,
                                'yolo_detection': True
                            })
            
            return detections[:self.max_detections]  # Limit for speed
            
        except Exception as e:
            return []
    
    def grid_detect_fast(self, frame):
        """Fast grid-based detection (fallback when YOLO not available)"""
        height, width = frame.shape[:2]
        
        # Use 2x2 grid for speed
        grid_size = 2
        cell_height = height // grid_size
        cell_width = width // grid_size
        
        detections = []
        
        for i in range(grid_size):
            for j in range(grid_size):
                y1 = i * cell_height
                y2 = min((i + 1) * cell_height, height)
                x1 = j * cell_width
                x2 = min((j + 1) * cell_width, width)
                
                # Skip small regions
                if (y2 - y1) < 100 or (x2 - x1) < 100:
                    continue
                
                cell = frame[y1:y2, x1:x2]
                class_name, confidence = self.keras_classify_region(cell)
                
                if confidence > self.confidence_threshold:
                    detections.append({
                        'bbox': (x1, y1, x2, y2),
                        'class': class_name,
                        'confidence': confidence,
                        'yolo_detection': False
                    })
        
        return detections
    
    def analyze_frame_optimized(self, frame):
        """Optimized frame analysis combining YOLO + Keras"""
        start_time = time.time()
        
        # Use YOLO for object detection if available, otherwise use grid
        if self.yolo_model:
            detections = self.yolo_detect_objects(frame)
            
            # Enhance YOLO detections with Keras classification
            enhanced_detections = []
            for det in detections:
                x1, y1, x2, y2 = det['bbox']
                
                # Extract region for Keras classification
                region = frame[y1:y2, x1:x2]
                if region.shape[0] > 50 and region.shape[1] > 50:
                    keras_class, keras_conf = self.keras_classify_region(region)
                    
                    # Combine YOLO and Keras results
                    final_class = keras_class if keras_conf > 0.5 else det['class']
                    final_conf = max(det['confidence'], keras_conf)
                    
                    enhanced_detections.append({
                        'bbox': det['bbox'],
                        'class': final_class,
                        'confidence': final_conf,
                        'yolo_class': det['class'],
                        'keras_class': keras_class,
                        'keras_confidence': keras_conf
                    })
                else:
                    enhanced_detections.append(det)
            
            detections = enhanced_detections
        else:
            # Fallback to grid detection
            detections = self.grid_detect_fast(frame)
        
        # Add material classification and waste determination
        final_detections = []
        for det in detections:
            material = self.classify_material_fast(det['class'])
            is_waste = self.is_waste_fast(det['class'], det['confidence'])
            
            # Determine biodegradability
            biodegradable = material in ['organic', 'paper']
            
            final_detections.append({
                **det,
                'material': material,
                'is_waste': is_waste,
                'biodegradable': biodegradable
            })
        
        processing_time = time.time() - start_time
        self.detection_times.append(processing_time)
        
        return final_detections
    
    def draw_optimized_results(self, frame, detections):
        """Fast result visualization"""
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            class_name = det['class']
            confidence = det['confidence']
            material = det['material']
            is_waste = det['is_waste']
            biodegradable = det['biodegradable']
            
            # Get color
            color = self.colors.get(material, self.colors['unknown'])
            
            # Draw bounding box
            thickness = 3 if is_waste else 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            # Prepare label
            waste_status = "WASTE" if is_waste else "CLEAN"
            bio_status = "BIO" if biodegradable else "NON-BIO"
            
            label = f"{class_name.upper()}"
            status_label = f"{waste_status} | {bio_status}"
            conf_label = f"{confidence:.0%}"
            
            # Draw labels with background
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            
            # Main label
            cv2.rectangle(frame, (x1, y1 - 60), (x1 + max(label_size[0], 120) + 10, y1), color, -1)
            cv2.putText(frame, label, (x1 + 5, y1 - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            cv2.putText(frame, status_label, (x1 + 5, y1 - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
            cv2.putText(frame, conf_label, (x1 + 5, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
            
            # Draw center indicator
            center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
            
            if is_waste:
                if biodegradable:
                    cv2.circle(frame, (center_x, center_y), 8, (0, 255, 0), -1)  # Green for biodegradable waste
                    cv2.putText(frame, "♻", (center_x - 4, center_y + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
                else:
                    cv2.circle(frame, (center_x, center_y), 8, (255, 0, 0), -1)  # Red for non-biodegradable waste
                    cv2.putText(frame, "X", (center_x - 4, center_y + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            else:
                cv2.circle(frame, (center_x, center_y), 8, (255, 255, 255), -1)  # White for clean
                cv2.putText(frame, "✓", (center_x - 4, center_y + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        
        return frame
    
    def draw_performance_info(self, frame, detections):
        """Draw performance information"""
        height, width = frame.shape[:2]
        
        # FPS calculation
        if self.fps_counter:
            avg_fps = 1.0 / np.mean(self.fps_counter)
            fps_color = (0, 255, 0) if avg_fps > 20 else (255, 255, 0) if avg_fps > 10 else (255, 0, 0)
            cv2.putText(frame, f"FPS: {avg_fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, fps_color, 2)
        
        # Detection info
        waste_count = sum(1 for d in detections if d['is_waste'])
        clean_count = len(detections) - waste_count
        
        cv2.putText(frame, f"Objects: {len(detections)} | Waste: {waste_count} | Clean: {clean_count}", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Processing time
        if self.detection_times:
            avg_time = np.mean(self.detection_times) * 1000
            time_color = (0, 255, 0) if avg_time < 50 else (255, 255, 0) if avg_time < 100 else (255, 0, 0)
            cv2.putText(frame, f"Processing: {avg_time:.0f}ms", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, time_color, 1)
        
        # Material breakdown
        if detections:
            materials = Counter([d['material'] for d in detections])
            y_offset = 120
            for material, count in materials.most_common(3):
                color = self.colors.get(material, (255, 255, 255))
                cv2.putText(frame, f"{material.title()}: {count}", (10, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                y_offset += 20
        
        # Legend
        legend_y = height - 80
        cv2.putText(frame, "Legend: ♻=Biodegradable X=Non-Bio ✓=Clean", 
                   (10, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # Controls
        cv2.putText(frame, "Controls: Q=Quit | SPACE=Pause | C=Capture", 
                   (10, height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        return frame
    
    def run_optimized_live_detection(self, camera_index=0):
        """Run optimized live detection with maximum performance"""
        # Initialize camera with optimal settings
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            print(f"❌ Could not open camera {camera_index}")
            return False
        
        # Optimize camera settings for speed
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)   # Lower resolution for speed
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)      # Minimize buffer lag
        
        print("🎥 Optimized Live Detection Started!")
        print("🚀 Features:")
        print("  • YOLOv8 + Keras hybrid detection" if self.yolo_model else "  • Keras-based grid detection")
        print("  • Real-time material classification")
        print("  • Waste vs Clean identification")
        print("  • Biodegradable classification")
        print("  • Optimized for maximum FPS")
        print("\nControls:")
        print("  'q' - Quit")
        print("  'c' - Capture frame")
        print("  's' - Show statistics")
        print("  SPACE - Pause/Resume")
        
        frame_count = 0
        last_time = time.time()
        paused = False
        
        current_detections = []
        
        try:
            while True:
                if not paused:
                    ret, frame = cap.read()
                    if not ret:
                        print("❌ Could not read frame")
                        break
                    
                    # Calculate FPS
                    current_time = time.time()
                    if last_time > 0:
                        frame_time = current_time - last_time
                        self.fps_counter.append(frame_time)
                    last_time = current_time
                    
                    # Process every N frames for performance
                    if frame_count % self.processing_every_n_frames == 0:
                        current_detections = self.analyze_frame_optimized(frame)
                    
                    # Draw results
                    display_frame = self.draw_optimized_results(frame.copy(), current_detections)
                    display_frame = self.draw_performance_info(display_frame, current_detections)
                    
                    frame_count += 1
                else:
                    display_frame = frame
                    cv2.putText(display_frame, "PAUSED - Press SPACE to resume", 
                               (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
                cv2.imshow('🚀 Optimized Live Trash Detection', display_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('c'):
                    timestamp = int(time.time())
                    filename = f"optimized_detection_{timestamp}.jpg"
                    cv2.imwrite(filename, display_frame)
                    print(f"📸 Captured: {filename}")
                elif key == ord('s'):
                    self.print_statistics(current_detections)
                elif key == ord(' '):
                    paused = not paused
                    print(f"{'⏸️ Paused' if paused else '▶️ Resumed'}")
                
        except KeyboardInterrupt:
            print("\n🛑 Stopped by user")
        except Exception as e:
            print(f"❌ Error: {e}")
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("🔚 Optimized detection stopped")
        
        return True
    
    def print_statistics(self, detections):
        """Print current detection statistics"""
        print(f"\n{'='*50}")
        print("📊 OPTIMIZED DETECTION STATISTICS")
        print(f"{'='*50}")
        
        if self.fps_counter:
            avg_fps = 1.0 / np.mean(self.fps_counter)
            print(f"⚡ Average FPS: {avg_fps:.1f}")
        
        if self.detection_times:
            avg_time = np.mean(self.detection_times) * 1000
            print(f"🔄 Average Processing Time: {avg_time:.1f}ms")
        
        print(f"🎯 Current Detections: {len(detections)}")
        
        if detections:
            waste_items = [d for d in detections if d['is_waste']]
            clean_items = [d for d in detections if not d['is_waste']]
            biodegradable_items = [d for d in detections if d['biodegradable']]
            
            print(f"🗑️ Waste Items: {len(waste_items)}")
            print(f"✨ Clean Items: {len(clean_items)}")
            print(f"♻️ Biodegradable: {len(biodegradable_items)}")
            
            # Material breakdown
            materials = Counter([d['material'] for d in detections])
            print(f"\n🧱 Materials Detected:")
            for material, count in materials.items():
                print(f"  {material.title()}: {count}")
            
            # Top detections
            sorted_detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
            print(f"\n🏆 Top Detections:")
            for i, det in enumerate(sorted_detections[:3]):
                status = "WASTE" if det['is_waste'] else "CLEAN"
                bio = "BIO" if det['biodegradable'] else "NON-BIO"
                print(f"  {i+1}. {det['class'].title()} ({det['confidence']:.0%}) - {status} | {bio}")
        
        print(f"{'='*50}")

def main():
    """Main function for optimized live detection"""
    print("🚀 OPTIMIZED LIVE TRASH DETECTION SYSTEM")
    print("=" * 60)
    print("⚡ Features:")
    print("  • Ultra-fast YOLOv8 + Keras hybrid detection")
    print("  • Real-time material classification")
    print("  • Waste vs Clean identification")
    print("  • Biodegradable vs Non-biodegradable classification")
    print("  • Optimized for maximum FPS and accuracy")
    
    # Check required files
    if not os.path.exists("keras_Model.h5"):
        print("❌ keras_Model.h5 not found!")
        return
    
    if not os.path.exists("labels.txt"):
        print("❌ labels.txt not found!")
        return
    
    # Initialize detector
    print("\n🔧 Initializing optimized detector...")
    try:
        detector = OptimizedLiveDetector()
    except Exception as e:
        print(f"❌ Failed to initialize: {e}")
        return
    
    # Check cameras
    print("\n📹 Checking cameras...")
    available_cameras = []
    for i in range(3):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                available_cameras.append(i)
                print(f"  ✅ Camera {i}: {frame.shape[1]}x{frame.shape[0]}")
            cap.release()
    
    if not available_cameras:
        print("❌ No cameras found!")
        return
    
    camera_index = available_cameras[0]
    print(f"🎥 Using camera {camera_index}")
    
    # Performance tips
    print(f"\n💡 PERFORMANCE TIPS:")
    print("  • Close other applications for better FPS")
    print("  • Ensure good lighting for better accuracy")
    print("  • Keep objects clearly visible in frame")
    print("  • YOLOv8 provides faster object detection")
    print("  • Keras model ensures accurate classification")
    
    # Start detection
    print(f"\n🚀 Starting optimized live detection...")
    try:
        detector.run_optimized_live_detection(camera_index)
    except KeyboardInterrupt:
        print("\n🛑 Stopped by user")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()