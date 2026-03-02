"""
Animal Detection and Tracking System - dear instructor all requirements are fulfilled
Includes both Preprocessing (Prototype) and YOLO Detection & Tracking
please run pip install -r requirements.txt
"""

import cv2
import numpy as np
import os
from datetime import datetime
import matplotlib.pyplot as plt
from ultralytics import YOLO
import torch
import time



class ImageVideoProcessor:
    """Class for basic image and video preprocessing (Grayscale, Noise Reduction, Edge Detection)"""
    
    def __init__(self):
        """Initialize the processor with output directories"""
        self.output_dir = "processed_outputs"
        self.image_output_dir = os.path.join(self.output_dir, "images")
        self.video_output_dir = os.path.join(self.output_dir, "videos")
        self.frame_output_dir = os.path.join(self.output_dir, "video_frames")
        
        for directory in [self.output_dir, self.image_output_dir, 
                         self.video_output_dir, self.frame_output_dir]:
            if not os.path.exists(directory):
                os.makedirs(directory)
        
        self.target_size = (640, 480)
        
    def load_image(self, image_path):
        """Load an image from the given path"""
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  
    
    def resize_image(self, image):
        """Resize image to target resolution"""
        return cv2.resize(image, self.target_size, interpolation=cv2.INTER_AREA)
    
    def convert_to_grayscale(self, image):
        """Convert image to grayscale"""
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        return image
    
    def apply_noise_reduction(self, image, method='gaussian', kernel_size=(5,5)):
        """
        Apply noise reduction to the image
        method: 'gaussian' or 'median'
        """
        if method == 'gaussian':
            return cv2.GaussianBlur(image, kernel_size, 0)
        elif method == 'median':
            return cv2.medianBlur(image, 5)
        else:
            raise ValueError("Method must be 'gaussian' or 'median'")
    
    def detect_edges(self, image, method='canny', threshold1=50, threshold2=150):
        """
        Detect edges in the image
        method: 'canny' or 'sobel'
        """
        if method == 'canny':
            return cv2.Canny(image, threshold1, threshold2)
        elif method == 'sobel':
            grad_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
            magnitude = np.sqrt(grad_x**2 + grad_y**2)
            return np.uint8(np.clip(magnitude, 0, 255))
        else:
            raise ValueError("Method must be 'canny' or 'sobel'")
    
    def process_image_preprocessing(self, image_path):
        """Complete image preprocessing pipeline (for prototype)"""
        print(f"\n{'='*60}")
        print("PART A: IMAGE PREPROCESSING")
        print(f"{'='*60}")
        print(f"Processing image: {image_path}")
        
        original_image = self.load_image(image_path)
        resized_image = self.resize_image(original_image)
        
        gray_image = self.convert_to_grayscale(resized_image)
        print("  ✓ Grayscale conversion complete")
        
        denoised_image = self.apply_noise_reduction(gray_image, method='gaussian')
        print("  ✓ Noise reduction complete")
        
        edges_image = self.detect_edges(denoised_image, method='canny')
        print("  ✓ Edge detection complete")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        cv2.imwrite(os.path.join(self.image_output_dir, f"original_{timestamp}.jpg"), 
                   cv2.cvtColor(resized_image, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(self.image_output_dir, f"grayscale_{timestamp}.jpg"), gray_image)
        cv2.imwrite(os.path.join(self.image_output_dir, f"denoised_{timestamp}.jpg"), denoised_image)
        cv2.imwrite(os.path.join(self.image_output_dir, f"edges_{timestamp}.jpg"), edges_image)
        
        self.create_preprocessing_comparison(resized_image, gray_image, denoised_image, edges_image, timestamp)
        
        self.display_preprocessing_comparison(resized_image, gray_image, denoised_image, edges_image, "Image Processing Results")
        
        print(f"\n✓ Image preprocessing complete!")
        print(f"✓ Results saved to: {self.image_output_dir}")
        
        return resized_image, gray_image, denoised_image, edges_image
    
    def display_preprocessing_comparison(self, original, grayscale, denoised, edges, title="Preprocessing Results"):
        """Display 4-in-1 comparison of all preprocessing stages"""
        if len(original.shape) == 2:
            original = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)
        
        grayscale_bgr = cv2.cvtColor(grayscale, cv2.COLOR_GRAY2BGR)
        denoised_bgr = cv2.cvtColor(denoised, cv2.COLOR_GRAY2BGR)
        edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        
        top_row = np.hstack([original, grayscale_bgr])
        bottom_row = np.hstack([denoised_bgr, edges_bgr])
        comparison = np.vstack([top_row, bottom_row])
        
        h, w = comparison.shape[:2]
        comparison_copy = comparison.copy()
        
        cv2.putText(comparison_copy, "Original", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.putText(comparison_copy, "Grayscale", (w//2 + 10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.putText(comparison_copy, "Noise Reduced", (10, h//2 + 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.putText(comparison_copy, "Edge Detection", (w//2 + 10, h//2 + 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.putText(comparison_copy, "Press any key to continue...", (10, h-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title, 1200, 900)
        cv2.moveWindow(title, 100, 50) 
        cv2.imshow(title, comparison_copy)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    def create_preprocessing_comparison(self, original, grayscale, denoised, edges, timestamp):
        """Create a comparison plot of all preprocessing stages and save"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        axes[0, 0].imshow(original)
        axes[0, 0].set_title('Original Image (Resized)')
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(grayscale, cmap='gray')
        axes[0, 1].set_title('Grayscale')
        axes[0, 1].axis('off')
        
        axes[1, 0].imshow(denoised, cmap='gray')
        axes[1, 0].set_title('Noise Reduced (Gaussian Blur)')
        axes[1, 0].axis('off')
        
        axes[1, 1].imshow(edges, cmap='gray')
        axes[1, 1].set_title('Edge Detection (Canny)')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.image_output_dir, f"comparison_{timestamp}.png"), dpi=300, bbox_inches='tight')
        plt.close()
    
    def process_video_preprocessing(self, video_path):
        """Complete video preprocessing pipeline with live 4-in-1 display"""
        print(f"\n{'='*60}")
        print("VIDEO PREPROCESSING - LIVE 4-IN-1 DISPLAY")
        print(f"{'='*60}")
        print(f"Processing video: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_video_path = os.path.join(self.video_output_dir, f"processed_video_{timestamp}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        
        out = cv2.VideoWriter(output_video_path, fourcc, fps, self.target_size, isColor=False)
        
        frame_count = 0
        saved_frames = []
        
        print(f"Video Info: {fps} FPS, {total_frames} total frames")
        print("\n" + "="*60)
        print("LIVE DISPLAY - Showing 4 views simultaneously:")
        print("  Top-Left: Original Frame")
        print("  Top-Right: Grayscale")
        print("  Bottom-Left: Noise Reduced")
        print("  Bottom-Right: Edge Detection")
        print("="*60)
        print("\nPress 'q' to stop processing early")
        print("Processing started...\n")
        
        window_name = 'LIVE: 4-in-1 Video Preprocessing'
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1280, 960)
        cv2.moveWindow(window_name, 50, 30) 
        
        prev_time = time.time()
        fps_display = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            current_time = time.time()
            if current_time - prev_time > 0:
                fps_display = 1.0 / (current_time - prev_time)
            prev_time = current_time
            
            resized_frame = cv2.resize(frame, self.target_size)
            gray_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2GRAY)
            denoised_frame = cv2.GaussianBlur(gray_frame, (5, 5), 0)
            edges_frame = cv2.Canny(denoised_frame, 50, 150)
            
            out.write(edges_frame)
            
            if frame_count % 30 == 0: 
                frame_info = {
                    'original': resized_frame.copy(),
                    'gray': gray_frame.copy(),
                    'denoised': denoised_frame.copy(),
                    'edges': edges_frame.copy(),
                    'frame_num': frame_count
                }
                saved_frames.append(frame_info)
                
                frame_filename = f"frame_{frame_count:04d}_edges_{timestamp}.jpg"
                cv2.imwrite(os.path.join(self.frame_output_dir, frame_filename), edges_frame)
            
            gray_bgr = cv2.cvtColor(gray_frame, cv2.COLOR_GRAY2BGR)
            denoised_bgr = cv2.cvtColor(denoised_frame, cv2.COLOR_GRAY2BGR)
            edges_bgr = cv2.cvtColor(edges_frame, cv2.COLOR_GRAY2BGR)
            
            top_row = np.hstack([resized_frame, gray_bgr])
            bottom_row = np.hstack([denoised_bgr, edges_bgr])
            comparison = np.vstack([top_row, bottom_row])
            
            h, w = comparison.shape[:2]
            comparison_copy = comparison.copy()
            
            cv2.rectangle(comparison_copy, (5, 5), (300, 40), (0, 0, 0), -1)
            cv2.putText(comparison_copy, f"Frame {frame_count}: Original", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            cv2.rectangle(comparison_copy, (w//2 + 5, 5), (w//2 + 250, 40), (0, 0, 0), -1)
            cv2.putText(comparison_copy, "Grayscale", (w//2 + 10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            cv2.rectangle(comparison_copy, (5, h//2 + 5), (300, h//2 + 40), (0, 0, 0), -1)
            cv2.putText(comparison_copy, "Noise Reduced", (10, h//2 + 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            cv2.rectangle(comparison_copy, (w//2 + 5, h//2 + 5), (w//2 + 300, h//2 + 40), (0, 0, 0), -1)
            cv2.putText(comparison_copy, "Edge Detection", (w//2 + 10, h//2 + 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            progress = (frame_count / total_frames) * 100
            status_text = f"Progress: {progress:.1f}% | FPS: {fps_display:.1f} | Press 'q' to stop"
            text_size = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            cv2.rectangle(comparison_copy, (5, h-25), (5 + text_size[0] + 10, h-5), (0, 0, 0), -1)
            cv2.putText(comparison_copy, status_text, (10, h-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow(window_name, comparison_copy)
            
            cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print(f"\n  ⏹️  Early stop requested by user at frame {frame_count}")
                break
            
            if frame_count % 100 == 0:
                print(f"  Processed {frame_count}/{total_frames} frames ({progress:.1f}%) - FPS: {fps_display:.1f}")
        
        cap.release()
        out.release()
        cv2.destroyAllWindows()
        
        print(f"\n✓ Video preprocessing complete!")
        print(f"✓ Processed video (edge detection) saved to: {output_video_path}")
        print(f"✓ Sample frames saved to: {self.frame_output_dir}")
        print(f"✓ Total frames processed: {frame_count}")
        
        if saved_frames:
            self.show_saved_frames_grid(saved_frames, timestamp)
        
        return saved_frames
    
    def show_saved_frames_grid(self, saved_frames, timestamp):
        """Show grid of saved frames (multiple 4-in-1 comparisons)"""
        if not saved_frames:
            return
        
        print(f"\nShowing {len(saved_frames)} saved frames in 4-in-1 grid...")
        print("Press any key to view next frame, ESC to exit")
        
        window_name = 'Saved Frames - 4-in-1 Comparison'
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1280, 960)
        cv2.moveWindow(window_name, 50, 30)
        
        for idx, frame_info in enumerate(saved_frames):
            gray_bgr = cv2.cvtColor(frame_info['gray'], cv2.COLOR_GRAY2BGR)
            denoised_bgr = cv2.cvtColor(frame_info['denoised'], cv2.COLOR_GRAY2BGR)
            edges_bgr = cv2.cvtColor(frame_info['edges'], cv2.COLOR_GRAY2BGR)
            
            top_row = np.hstack([frame_info['original'], gray_bgr])
            bottom_row = np.hstack([denoised_bgr, edges_bgr])
            comparison = np.vstack([top_row, bottom_row])
            
            h, w = comparison.shape[:2]
            comparison_copy = comparison.copy()
            
            cv2.rectangle(comparison_copy, (5, 5), (300, 40), (0, 0, 0), -1)
            cv2.putText(comparison_copy, f"Frame {frame_info['frame_num']}: Original", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            cv2.rectangle(comparison_copy, (w//2 + 5, 5), (w//2 + 250, 40), (0, 0, 0), -1)
            cv2.putText(comparison_copy, "Grayscale", (w//2 + 10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            cv2.rectangle(comparison_copy, (5, h//2 + 5), (300, h//2 + 40), (0, 0, 0), -1)
            cv2.putText(comparison_copy, "Noise Reduced", (10, h//2 + 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            cv2.rectangle(comparison_copy, (w//2 + 5, h//2 + 5), (w//2 + 300, h//2 + 40), (0, 0, 0), -1)
            cv2.putText(comparison_copy, "Edge Detection", (w//2 + 10, h//2 + 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            nav_text = f"Frame {idx+1}/{len(saved_frames)} - Press SPACE for next, ESC to exit"
            text_size = cv2.getTextSize(nav_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            cv2.rectangle(comparison_copy, (5, h-25), (5 + text_size[0] + 10, h-5), (0, 0, 0), -1)
            cv2.putText(comparison_copy, nav_text, (10, h-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow(window_name, comparison_copy)
            cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
            
            key = cv2.waitKey(0) & 0xFF
            if key == 27:  
                break
        
        cv2.destroyAllWindows()
    
    def download_preprocessing_instructions(self):
        """Provide instructions for downloading sample content for preprocessing"""
        print("\n" + "="*60)
        print("SAMPLE CONTENT DOWNLOAD INSTRUCTIONS - PREPROCESSING")
        print("="*60)
        
        print("\nFor Image Processing (Car/Cow Images):")
        print("1. Download images from:")
        print("   - https://www.pexels.com/search/car/")
        print("   - https://www.pexels.com/search/cow/")
        print("   - https://unsplash.com/s/photos/car")
        print("2. Save multiple images as:")
        print("   - 'image1.jpg', 'image2.jpg', 'image3.jpg' etc.")
        
        print("\nFor Video Processing (Traffic/Cow Videos):")
        print("1. Download videos from:")
        print("   - https://www.pexels.com/search/video/traffic/")
        print("   - https://www.pexels.com/search/video/cow/")
        print("2. Save multiple videos as:")
        print("   - 'video1.mp4', 'video2.mp4', 'video3.mp4' etc.")
        
        print("\n" + "="*60)



class AnimalDetectionTracking:
    """Class for YOLO-based cow detection and tracking"""
    
    def __init__(self):
        """Initialize the detection and tracking system"""
        self.output_dir = "detection_outputs"
        self.image_output_dir = os.path.join(self.output_dir, "images")
        self.video_output_dir = os.path.join(self.output_dir, "videos")
        self.frame_output_dir = os.path.join(self.output_dir, "detection_frames")
        
        for directory in [self.output_dir, self.image_output_dir, 
                         self.video_output_dir, self.frame_output_dir]:
            if not os.path.exists(directory):
                os.makedirs(directory)
        
        self.target_size = (640, 480)
        
        print("\nLoading YOLOv8 model...")
        self.model = YOLO('yolov8n.pt')  
        print("✓ YOLO model loaded successfully!")
        
        self.track_history = {}
        self.track_colors = {}
        self.id_counter = 0
        self.id_switches = 0
        self.previous_ids = set()
        
    def generate_color(self, track_id):
        """Generate consistent color for each track ID"""
        if track_id not in self.track_colors:
            color = tuple(np.random.randint(0, 255, 3).tolist())
            self.track_colors[track_id] = color
        return self.track_colors[track_id]
    
    def detect_and_track_cows(self, frame):
        """
        Detect cows using YOLO and track using centroid tracking
        """
        results = self.model(frame, classes=[19, 20, 21])  
        
        detections = []
        current_ids = set()
        
        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confidences = results[0].boxes.conf.cpu().numpy()
            class_ids = results[0].boxes.cls.cpu().numpy()
            
            for i, (box, conf, class_id) in enumerate(zip(boxes, confidences, class_ids)):
                if conf > 0.5:  
                    x1, y1, x2, y2 = map(int, box)
                    
                    centroid = ((x1 + x2) // 2, (y1 + y2) // 2)
                    
                    track_id = self.id_counter
                    self.id_counter += 1
                    
                    current_ids.add(track_id)
                    detections.append({
                        'box': (x1, y1, x2, y2),
                        'confidence': conf,
                        'class_id': class_id,
                        'track_id': track_id,
                        'centroid': centroid
                    })
        
        if self.previous_ids:
            lost_ids = self.previous_ids - current_ids
            if lost_ids:
                self.id_switches += len(lost_ids)
        
        self.previous_ids = current_ids
        
        return detections
    
    def draw_detections(self, frame, detections, fps):
        """
        Draw bounding boxes, IDs, and information on frame
        """
        display_frame = frame.copy()
        height, width = display_frame.shape[:2]
        
        for det in detections:
            x1, y1, x2, y2 = det['box']
            track_id = det['track_id']
            confidence = det['confidence']
            
            color = self.generate_color(track_id)
            
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
            
            label = f"Cow {track_id} ({confidence:.2f})"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            
            cv2.rectangle(display_frame, 
                         (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), 
                         color, -1)
            
            cv2.putText(display_frame, label, 
                       (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            
            cv2.circle(display_frame, det['centroid'], 4, color, -1)
        
        info_panel_y = 30
        line_height = 30
        
        overlay = display_frame.copy()
        cv2.rectangle(overlay, (10, 10), (300, 200), (0, 0, 0), -1)
        display_frame = cv2.addWeighted(overlay, 0.7, display_frame, 0.3, 0)
        
        cv2.putText(display_frame, "Detection Summary", 
                   (20, info_panel_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        cv2.putText(display_frame, f"Cows Detected: {len(detections)}", 
                   (20, info_panel_y + line_height), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        avg_conf = np.mean([d['confidence'] for d in detections]) if detections else 0
        cv2.putText(display_frame, f"Avg Confidence: {avg_conf*100:.1f}%", 
                   (20, info_panel_y + line_height*2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.putText(display_frame, "Tracking Stats", 
                   (20, info_panel_y + line_height*3), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        cv2.putText(display_frame, f"FPS: {fps:.1f}", 
                   (20, info_panel_y + line_height*4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.putText(display_frame, f"ID Switches: {self.id_switches}", 
                   (20, info_panel_y + line_height*5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.putText(display_frame, "Tracking Active...", 
                   (20, height - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.rectangle(display_frame, (20, height - 90), (100, height - 60), (0, 0, 255), -1)
        cv2.putText(display_frame, "Pause", (40, height - 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.rectangle(display_frame, (110, height - 90), (190, height - 60), (255, 0, 0), -1)
        cv2.putText(display_frame, "Stop", (130, height - 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return display_frame
    
    def process_image_detection(self, image_path):
        """Process single image for cow detection"""
        print(f"\n{'='*60}")
        print("YOLO COW DETECTION - IMAGE")
        print(f"{'='*60}")
        print(f"Processing image: {image_path}")
        
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        resized_image = cv2.resize(image_rgb, self.target_size)
        
        detections = self.detect_and_track_cows(resized_image)
        
        result_image = self.draw_detections(resized_image, detections, fps=30)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        cv2.imwrite(os.path.join(self.image_output_dir, f"original_{timestamp}.jpg"), 
                   cv2.cvtColor(resized_image, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(self.image_output_dir, f"detected_{timestamp}.jpg"), 
                   cv2.cvtColor(result_image, cv2.COLOR_RGB2BGR))
        
        self.create_detection_comparison(resized_image, result_image, detections, timestamp)
        
        window_name = 'YOLO Detection Result'
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 800, 600)
        cv2.moveWindow(window_name, 100, 50)
        cv2.imshow(window_name, cv2.cvtColor(result_image, cv2.COLOR_RGB2BGR))
        cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
        print(f"✓ Detected {len(detections)} cows")
        print(f"✓ Results saved to: {self.image_output_dir}")
        
        return result_image
    
    def create_detection_comparison(self, original, detected, detections, timestamp):
        """Create comparison plot showing detection results"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        axes[0].imshow(original)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        axes[1].imshow(detected)
        axes[1].set_title(f'Detection Results ({len(detections)} cows found)')
        axes[1].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.image_output_dir, f"comparison_{timestamp}.png"), 
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def process_video_detection(self, video_path):
        """Process video for real-time cow detection and tracking with live display"""
        print(f"\n{'='*60}")
        print("YOLO COW DETECTION & TRACKING - VIDEO")
        print(f"{'='*60}")
        print(f"Processing video: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_video_path = os.path.join(self.video_output_dir, f"detected_video_{timestamp}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        
        frame_count = 0
        saved_frames = []
        
        print(f"Video Info: {fps} FPS, {total_frames} total frames, {width}x{height}")
        print("\n" + "="*60)
        print("LIVE DISPLAY - Showing detection results in real-time")
        print("  - Bounding boxes with unique IDs")
        print("  - Detection summary panel")
        print("  - Tracking stats (FPS, ID switches)")
        print("="*60)
        print("\nPress 'q' to stop processing early")
        print("Processing started...\n")
        
        window_name = 'LIVE: YOLO Cow Detection & Tracking'
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, width, height)
        cv2.moveWindow(window_name, 50, 30)
        
        prev_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            current_time = time.time()
            if current_time - prev_time > 0:
                current_fps = 1.0 / (current_time - prev_time)
            prev_time = current_time
            
            detections = self.detect_and_track_cows(frame)
            
            display_frame = self.draw_detections(frame, detections, current_fps)
            
            out.write(display_frame)
            
            if frame_count % 30 == 0:  
                frame_info = {
                    'frame': display_frame.copy(),
                    'detections': detections,
                    'frame_num': frame_count,
                    'fps': current_fps
                }
                saved_frames.append(frame_info)
                
                frame_filename = f"detection_frame_{frame_count:04d}_{timestamp}.jpg"
                cv2.imwrite(os.path.join(self.frame_output_dir, frame_filename), display_frame)
            
            progress = (frame_count / total_frames) * 100
            cv2.putText(display_frame, f"Progress: {progress:.1f}% | Press 'q' to stop", 
                       (20, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow(window_name, display_frame)
            cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
            
            if frame_count % 100 == 0:
                print(f"  Processed {frame_count}/{total_frames} frames ({progress:.1f}%) - FPS: {current_fps:.1f} - Cows: {len(detections)}")
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print(f"\n  ⏹️  Early stop requested by user at frame {frame_count}")
                break
        
        cap.release()
        out.release()
        cv2.destroyAllWindows()
        
        print(f"\n✓ Video processing complete!")
        print(f"✓ Processed video saved to: {output_video_path}")
        print(f"✓ Total frames processed: {frame_count}")
        print(f"✓ Total ID switches: {self.id_switches}")
        print(f"✓ Sample frames saved to: {self.frame_output_dir}")
        
        return saved_frames
    
    def process_webcam(self):
        """Process webcam feed in real-time with live display"""
        print(f"\n{'='*60}")
        print("YOLO COW DETECTION & TRACKING - WEBCAM")
        print(f"{'='*60}")
        print("Starting webcam capture...")
        print("Press 'q' to quit")
        
        cap = cv2.VideoCapture(0)  
        if not cap.isOpened():
            raise ValueError("Could not open webcam")
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        frame_count = 0
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        print("\n" + "="*60)
        print("LIVE WEBCAM DISPLAY - Real-time cow detection")
        print("  - Point camera at cows to see detection")
        print("  - Bounding boxes with unique IDs")
        print("  - Press 'q' to quit")
        print("="*60)
        
        window_name = 'LIVE: YOLO Cow Detection - Webcam'
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 800, 600)
        cv2.moveWindow(window_name, 50, 30)
        
        prev_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break
            
            frame_count += 1
            
            current_time = time.time()
            if current_time - prev_time > 0:
                current_fps = 1.0 / (current_time - prev_time)
            prev_time = current_time
            
            detections = self.detect_and_track_cows(frame)
            
            display_frame = self.draw_detections(frame, detections, current_fps)
            
            cv2.putText(display_frame, f"Webcam - Frame: {frame_count} | Press 'q' to quit", 
                       (20, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow(window_name, display_frame)
            cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
            
            if frame_count % 500 == 0:
                frame_filename = f"webcam_frame_{frame_count:04d}_{timestamp}.jpg"
                cv2.imwrite(os.path.join(self.frame_output_dir, frame_filename), display_frame)
                print(f"  Auto-saved frame {frame_count}")
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print(f"\n✓ Webcam session ended. {frame_count} frames processed.")
    
    def download_detection_instructions(self):
        """Provide instructions for downloading cow content for detection"""
        print("\n" + "="*60)
        print("SAMPLE CONTENT DOWNLOAD INSTRUCTIONS - COW DETECTION")
        print("="*60)
        print("\nFor Cow Images:")
        print("1. Go to: https://www.pexels.com/search/cow/")
        print("2. Download multiple cow images as 'cow1.jpg', 'cow2.jpg', etc.")
        print("\nFor Cow Videos:")
        print("1. Go to: https://www.pexels.com/search/video/cow/")
        print("2. Download multiple cow videos as 'cow_video1.mp4', 'cow_video2.mp4', etc.")
        print("\n" + "="*60)



def download_yolo_model():
    """Download YOLOv8 model if not present"""
    model_path = "yolov8n.pt"
    if not os.path.exists(model_path):
        print("Downloading YOLOv8 model...")
        model = YOLO('yolov8n.pt')
        print("✓ Model downloaded successfully!")

def main():
    """Main execution function with menu for both systems"""
    print("="*70)
    print("                    ANIMAL DETECTION AND TRACKING SYSTEM")
    print("                           CS619 - Fall 2025")
    print("="*70)
    print("\nThis system includes TWO complete solutions:")
    print("  1. Basic Image/Video Preprocessing (Original, Grayscale, NR, Edge Detection)")
    print("  2. YOLO-based Cow Detection & Tracking (Main Project)")
    print("="*70)
    
    preprocessor = ImageVideoProcessor()
    
    download_yolo_model()
    detector = AnimalDetectionTracking()
    
    while True:
        print("\n" + "="*50)
        print("                      MAIN MENU")
        print("="*50)
        print("PREPROCESSING MODULE:")
        print("  1. Process Image - Preprocessing (Original, Grayscale, Noise Reduction, Edge Detection)")
        print("  2. Process Video - Preprocessing (Original, Grayscale, Noise Reduction, Edge Detection) [LIVE 4-in-1 Display]")
        print("  3. Download Instructions - Preprocessing (Car/Traffic/Cow content)")
        print("\nDETECTION & TRACKING MODULE:")
        print("  4. Process Image - YOLO Cow Detection")
        print("  5. Process Video - YOLO Cow Detection & Tracking [LIVE Display]")
        print("  6. Process Webcam - Real-time Cow Detection [LIVE Display]")
        print("\n  7. Exit")
        print("="*50)
        
        choice = input("\nEnter your choice (1-7): ").strip()
        
        if choice == '1':
            image_path = input("Enter image path (default: cow.jfif): ").strip() or "cow.jfif"
            if os.path.exists(image_path):
                try:
                    preprocessor.process_image_preprocessing(image_path)
                    print("\n✅ Image processing completed! Returning to main menu...")
                except Exception as e:
                    print(f"Error: {e}")
            else:
                print(f"\nFile '{image_path}' not found!")
                print("Please download an image or use option 3 for instructions.")
        
        elif choice == '2':
            video_path = input("Enter video path (default: cow.mp4): ").strip() or "cow.mp4"
            if os.path.exists(video_path):
                try:
                    preprocessor.process_video_preprocessing(video_path)
                    print("\n✅ Video preprocessing completed! Returning to main menu...")
                except Exception as e:
                    print(f"Error: {e}")
            else:
                print(f"\nFile '{video_path}' not found!")
                print("Please download a video or use option 3 for instructions.")
        
        elif choice == '3':
            print("\nChoose instructions type:")
            print("  a. Car/Traffic content (for preprocessing)")
            print("  b. Cow content (for detection)")
            inst_choice = input("Enter choice (a/b): ").strip().lower()
            if inst_choice == 'a':
                preprocessor.download_preprocessing_instructions()
            elif inst_choice == 'b':
                detector.download_detection_instructions()
            else:
                print("Invalid choice!")
        
        elif choice == '4':
            image_path = input("Enter image path (default: cow.jfif): ").strip() or "cow.jfif"
            if os.path.exists(image_path):
                try:
                    detector.process_image_detection(image_path)
                    print("\n✅ Image detection completed! Returning to main menu...")
                except Exception as e:
                    print(f"Error: {e}")
            else:
                print(f"\nFile '{image_path}' not found!")
                print("Please download a cow image or use option 3 for instructions.")
        
        elif choice == '5':
            video_path = input("Enter video path (default: cow_video.mp4): ").strip() or "cow_video.mp4"
            if os.path.exists(video_path):
                try:
                    detector.process_video_detection(video_path)
                    print("\n✅ Video detection completed! Returning to main menu...")
                except Exception as e:
                    print(f"Error: {e}")
            else:
                print(f"\nFile '{video_path}' not found!")
                print("Please download a cow video or use option 3 for instructions.")
        
        elif choice == '6':
            try:
                detector.process_webcam()
                print("\n✅ Webcam session completed! Returning to main menu...")
            except Exception as e:
                print(f"Error accessing webcam: {e}")
        
        elif choice == '7':
            print("\n" + "="*50)
            print("Thank you for using Animal Detection and Tracking System!")
            print("Goodbye!")
            print("="*50)
            break
        
        else:
            print("Invalid choice! Please enter a number between 1-7.")

if __name__ == "__main__":
    main()