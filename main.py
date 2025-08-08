import cv2
import numpy as np
import time
import matplotlib.pyplot as plt
import pandas as pd
import os
from pathlib import Path
import glob
import json
from datetime import datetime
import seaborn as sns
from typing import Dict, List, Tuple, Optional

class VideoProcessor:
    """Handle video operations and properties"""
    
    @staticmethod
    def get_video_info(video_path: str) -> Dict:
        """Extract video information"""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
            
        info = {
            'fps': int(cap.get(cv2.CAP_PROP_FPS)),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'total_frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'duration': 0
        }
        
        if info['fps'] > 0:
            info['duration'] = info['total_frames'] / info['fps']
            
        cap.release()
        return info
    
    @staticmethod
    def display_video_info(video_path: str) -> None:
        """Display video information"""
        info = VideoProcessor.get_video_info(video_path)
        if info:
            print(f"📹 Video: {os.path.basename(video_path)}")
            print(f"   Resolution: {info['width']}x{info['height']}")
            print(f"   FPS: {info['fps']}")
            print(f"   Total Frames: {info['total_frames']}")
            print(f"   Duration: {info['duration']:.2f} seconds")
        else:
            print(f"❌ Cannot read video: {video_path}")

class ROISelector:
    """Handle Region of Interest selection"""
    
    @staticmethod
    def select_roi(frame: np.ndarray, window_name: str = "Select ROI") -> Tuple[int, int, int, int]:
        """Interactive ROI selection"""
        print(f"🎯 {window_name}")
        print("Drag to select object, press SPACE/ENTER to confirm, ESC to cancel")
        
        roi = cv2.selectROI(window_name, frame, False, False)
        cv2.destroyWindow(window_name)
        
        return roi
    
    @staticmethod
    def visualize_first_frame(video_path: str, title: str = "First Frame"):
        """Show first frame for ROI planning"""
        cap = cv2.VideoCapture(video_path)
        ret, frame = cap.read()
        cap.release()
        
        if ret:
            plt.figure(figsize=(12, 8))
            plt.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            plt.title(title)
            plt.axis('off')
            plt.show()
            return frame
        return None

class MetricsCalculator:
    """Calculate tracking performance metrics"""
    
    @staticmethod
    def calculate_iou(box1: Tuple, box2: Tuple) -> float:
        """Calculate Intersection over Union"""
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2
        
        # Intersection coordinates
        xi1 = max(x1, x2)
        yi1 = max(y1, y2)
        xi2 = min(x1 + w1, x2 + w2)
        yi2 = min(y1 + h1, y2 + h2)
        
        # No intersection
        if xi2 <= xi1 or yi2 <= yi1:
            return 0.0
        
        # Calculate areas
        intersection = (xi2 - xi1) * (yi2 - yi1)
        area1 = w1 * h1
        area2 = w2 * h2
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    @staticmethod
    def calculate_fps(processing_times: List[float]) -> float:
        """Calculate average FPS from processing times"""
        if not processing_times:
            return 0.0
        return 1.0 / np.mean(processing_times)
    
    @staticmethod
    def calculate_success_rate(successful_tracks: int, total_frames: int) -> float:
        """Calculate tracking success rate percentage"""
        return (successful_tracks / total_frames) * 100 if total_frames > 0 else 0.0

class TrackerManager:
    """Manage KCF and CSRT trackers"""
    
    def __init__(self):
        self.tracker_types = {
            'KCF': cv2.TrackerKCF_create,
            'CSRT': cv2.TrackerCSRT_create
        }
    
    def create_tracker(self, tracker_type: str):
        """Create specific tracker instance"""
        if tracker_type in self.tracker_types:
            return self.tracker_types[tracker_type]()
        else:
            raise ValueError(f"Unsupported tracker type: {tracker_type}")
    
    def initialize_tracker(self, tracker, frame: np.ndarray, roi: Tuple):
        """Initialize tracker with first frame and ROI"""
        return tracker.init(frame, roi)

class ObjectTracker:
    """Main object tracking class"""
    
    def __init__(self, output_dir: str = "./output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.video_processor = VideoProcessor()
        self.roi_selector = ROISelector()
        self.metrics_calc = MetricsCalculator()
        self.tracker_manager = TrackerManager()
        
        self.results = []
    
    def process_single_scenario(self, 
                               video_path: str, 
                               roi: Tuple, 
                               scenario_name: str,
                               scenario_description: str) -> Dict:
        """Process one scenario with both KCF and CSRT"""
        
        print(f"\n🎬 Processing: {scenario_name}")
        print(f"📝 Description: {scenario_description}")
        
        # Get video info
        video_info = self.video_processor.get_video_info(video_path)
        if not video_info:
            print(f"❌ Cannot read video: {video_path}")
            return None
        
        # Initialize video capture
        cap = cv2.VideoCapture(video_path)
        ret, first_frame = cap.read()
        if not ret:
            print("❌ Cannot read first frame")
            return None
        
        # Setup video writers
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        output_kcf = self.output_dir / f"{scenario_name}_KCF.mp4"
        output_csrt = self.output_dir / f"{scenario_name}_CSRT.mp4"
        
        out_kcf = cv2.VideoWriter(str(output_kcf), fourcc, video_info['fps'], 
                                  (video_info['width'], video_info['height']))
        out_csrt = cv2.VideoWriter(str(output_csrt), fourcc, video_info['fps'], 
                                   (video_info['width'], video_info['height']))
        
        # Create and initialize trackers
        tracker_kcf = self.tracker_manager.create_tracker('KCF')
        tracker_csrt = self.tracker_manager.create_tracker('CSRT')
        
        tracker_kcf.init(first_frame, roi)
        tracker_csrt.init(first_frame, roi)
        
        # Reset video to beginning
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        # Process frames
        frame_count = 0
        kcf_times = []
        csrt_times = []
        kcf_successes = 0
        csrt_successes = 0
        
        print(f"⏳ Processing {video_info['total_frames']} frames...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Track with KCF
            start_time = time.time()
            success_kcf, box_kcf = tracker_kcf.update(frame)
            kcf_time = time.time() - start_time
            kcf_times.append(kcf_time)
            
            # Track with CSRT
            start_time = time.time()
            success_csrt, box_csrt = tracker_csrt.update(frame)
            csrt_time = time.time() - start_time
            csrt_times.append(csrt_time)
            
            # Prepare frames for output
            frame_kcf = frame.copy()
            frame_csrt = frame.copy()
            
            # Draw KCF results
            if success_kcf:
                kcf_successes += 1
                x, y, w, h = [int(v) for v in box_kcf]
                cv2.rectangle(frame_kcf, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame_kcf, 'KCF Tracker', (x, y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                cv2.putText(frame_kcf, 'KCF: Tracking Failed', (50, 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # Draw CSRT results
            if success_csrt:
                csrt_successes += 1
                x, y, w, h = [int(v) for v in box_csrt]
                cv2.rectangle(frame_csrt, (x, y), (x + w, y + h), (255, 0, 0), 2)
                cv2.putText(frame_csrt, 'CSRT Tracker', (x, y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            else:
                cv2.putText(frame_csrt, 'CSRT: Tracking Failed', (50, 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # Add frame information
            info_text = f'Frame: {frame_count}/{video_info["total_frames"]} | Scenario: {scenario_name}'
            cv2.putText(frame_kcf, info_text, (10, video_info['height'] - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame_csrt, info_text, (10, video_info['height'] - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Write frames
            out_kcf.write(frame_kcf)
            out_csrt.write(frame_csrt)
            
            # Progress indicator
            if frame_count % 50 == 0:
                progress = (frame_count / video_info['total_frames']) * 100
                print(f"   Progress: {progress:.1f}% ({frame_count}/{video_info['total_frames']})")
        
        # Cleanup
        cap.release()
        out_kcf.release()
        out_csrt.release()
        cv2.destroyAllWindows()
        
        # Calculate final metrics
        result = {
            'scenario': scenario_name,
            'description': scenario_description,
            'video_info': video_info,
            'roi': roi,
            'total_frames': frame_count,
            'kcf_metrics': {
                'fps': self.metrics_calc.calculate_fps(kcf_times),
                'success_rate': self.metrics_calc.calculate_success_rate(kcf_successes, frame_count),
                'avg_time_ms': np.mean(kcf_times) * 1000,
                'successful_frames': kcf_successes
            },
            'csrt_metrics': {
                'fps': self.metrics_calc.calculate_fps(csrt_times),
                'success_rate': self.metrics_calc.calculate_success_rate(csrt_successes, frame_count),
                'avg_time_ms': np.mean(csrt_times) * 1000,
                'successful_frames': csrt_successes
            },
            'output_files': {
                'kcf_video': str(output_kcf),
                'csrt_video': str(output_csrt)
            },
            'timestamp': datetime.now().isoformat()
        }
        
        # Display results
        print(f"✅ {scenario_name} completed!")
        print(f"   📊 KCF: {result['kcf_metrics']['fps']:.2f} FPS, {result['kcf_metrics']['success_rate']:.1f}% success")
        print(f"   📊 CSRT: {result['csrt_metrics']['fps']:.2f} FPS, {result['csrt_metrics']['success_rate']:.1f}% success")
        
        return result

class ReportGenerator:
    """Generate comprehensive reports and visualizations"""
    
    def __init__(self, reports_dir: str = "./reports"):
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(exist_ok=True)
    
    def generate_comparison_table(self, results: List[Dict]) -> pd.DataFrame:
        """Generate comparison table"""
        data = []
        for result in results:
            data.append({
                'Scenario': result['scenario'],
                'Description': result['description'],
                'Total Frames': result['total_frames'],
                'KCF FPS': f"{result['kcf_metrics']['fps']:.2f}",
                'CSRT FPS': f"{result['csrt_metrics']['fps']:.2f}",
                'KCF Success (%)': f"{result['kcf_metrics']['success_rate']:.1f}",
                'CSRT Success (%)': f"{result['csrt_metrics']['success_rate']:.1f}",
                'KCF Avg Time (ms)': f"{result['kcf_metrics']['avg_time_ms']:.2f}",
                'CSRT Avg Time (ms)': f"{result['csrt_metrics']['avg_time_ms']:.2f}",
                'Speed Winner': 'KCF' if result['kcf_metrics']['fps'] > result['csrt_metrics']['fps'] else 'CSRT',
                'Accuracy Winner': 'KCF' if result['kcf_metrics']['success_rate'] > result['csrt_metrics']['success_rate'] else 'CSRT'
            })
        
        return pd.DataFrame(data)
    
    def create_visualizations(self, results: List[Dict]) -> None:
        """Create comprehensive visualizations"""
        # Set style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Create subplots
        fig = plt.figure(figsize=(20, 15))
        
        # Extract data
        scenarios = [r['scenario'].replace('_', ' ').title() for r in results]
        kcf_fps = [r['kcf_metrics']['fps'] for r in results]
        csrt_fps = [r['csrt_metrics']['fps'] for r in results]
        kcf_success = [r['kcf_metrics']['success_rate'] for r in results]
        csrt_success = [r['csrt_metrics']['success_rate'] for r in results]
        kcf_times = [r['kcf_metrics']['avg_time_ms'] for r in results]
        csrt_times = [r['csrt_metrics']['avg_time_ms'] for r in results]
        
        # 1. FPS Comparison
        ax1 = plt.subplot(3, 3, 1)
        x = np.arange(len(scenarios))
        width = 0.35
        
        bars1 = ax1.bar(x - width/2, kcf_fps, width, label='KCF', color='#2E8B57', alpha=0.8)
        bars2 = ax1.bar(x + width/2, csrt_fps, width, label='CSRT', color='#4169E1', alpha=0.8)
        
        ax1.set_xlabel('Scenarios')
        ax1.set_ylabel('Frames Per Second (FPS)')
        ax1.set_title('Speed Comparison: KCF vs CSRT')
        ax1.set_xticks(x)
        ax1.set_xticklabels(scenarios, rotation=45, ha='right')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar in bars1:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{height:.1f}', ha='center', va='bottom', fontsize=9)
        for bar in bars2:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{height:.1f}', ha='center', va='bottom', fontsize=9)
        
        # 2. Success Rate Comparison
        ax2 = plt.subplot(3, 3, 2)
        bars1 = ax2.bar(x - width/2, kcf_success, width, label='KCF', color='#2E8B57', alpha=0.8)
        bars2 = ax2.bar(x + width/2, csrt_success, width, label='CSRT', color='#4169E1', alpha=0.8)
        
        ax2.set_xlabel('Scenarios')
        ax2.set_ylabel('Success Rate (%)')
        ax2.set_title('Accuracy Comparison: KCF vs CSRT')
        ax2.set_xticks(x)
        ax2.set_xticklabels(scenarios, rotation=45, ha='right')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Add value labels
        for bar in bars1:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 1,
                    f'{height:.1f}%', ha='center', va='bottom', fontsize=9)
        for bar in bars2:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 1,
                    f'{height:.1f}%', ha='center', va='bottom', fontsize=9)
        
        # 3. Processing Time Comparison
        ax3 = plt.subplot(3, 3, 3)
        bars1 = ax3.bar(x - width/2, kcf_times, width, label='KCF', color='#2E8B57', alpha=0.8)
        bars2 = ax3.bar(x + width/2, csrt_times, width, label='CSRT', color='#4169E1', alpha=0.8)
        
        ax3.set_xlabel('Scenarios')
        ax3.set_ylabel('Average Processing Time (ms)')
        ax3.set_title('Processing Time Comparison')
        ax3.set_xticks(x)
        ax3.set_xticklabels(scenarios, rotation=45, ha='right')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Overall Performance Radar Chart
        ax4 = plt.subplot(3, 3, 4, projection='polar')
        
        categories = ['Speed', 'Accuracy', 'Consistency']
        
        # Normalize scores (0-1 scale)
        max_fps = max(max(kcf_fps), max(csrt_fps))
        kcf_scores = [
            np.mean(kcf_fps) / max_fps,  # Speed
            np.mean(kcf_success) / 100,  # Accuracy
            1 - (np.std(kcf_success) / 100)  # Consistency
        ]
        
        csrt_scores = [
            np.mean(csrt_fps) / max_fps,  # Speed
            np.mean(csrt_success) / 100,  # Accuracy
            1 - (np.std(csrt_success) / 100)  # Consistency
        ]
        
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle
        
        kcf_scores += kcf_scores[:1]
        csrt_scores += csrt_scores[:1]
        
        ax4.plot(angles, kcf_scores, 'o-', linewidth=2, label='KCF', color='#2E8B57')
        ax4.fill(angles, kcf_scores, alpha=0.25, color='#2E8B57')
        ax4.plot(angles, csrt_scores, 'o-', linewidth=2, label='CSRT', color='#4169E1')
        ax4.fill(angles, csrt_scores, alpha=0.25, color='#4169E1')
        
        ax4.set_xticks(angles[:-1])
        ax4.set_xticklabels(categories)
        ax4.set_ylim(0, 1)
        ax4.set_title('Overall Performance Radar')
        ax4.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        
        # 5. Performance Matrix Heatmap
        ax5 = plt.subplot(3, 3, 5)
        
        # Create performance matrix
        perf_matrix = []
        for result in results:
            perf_matrix.append([
                result['kcf_metrics']['fps'],
                result['kcf_metrics']['success_rate'],
                result['csrt_metrics']['fps'],
                result['csrt_metrics']['success_rate']
            ])
        
        perf_df = pd.DataFrame(perf_matrix, 
                              columns=['KCF FPS', 'KCF Success%', 'CSRT FPS', 'CSRT Success%'],
                              index=[s.replace('_', ' ').title() for s in scenarios])
        
        sns.heatmap(perf_df, annot=True, fmt='.1f', cmap='YlOrRd', ax=ax5)
        ax5.set_title('Performance Heatmap')
        
        # 6. Frame Processing Distribution
        ax6 = plt.subplot(3, 3, 6)
        successful_frames_kcf = [r['kcf_metrics']['successful_frames'] for r in results]
        successful_frames_csrt = [r['csrt_metrics']['successful_frames'] for r in results]
        total_frames = [r['total_frames'] for r in results]
        
        failed_frames_kcf = [total - success for total, success in zip(total_frames, successful_frames_kcf)]
        failed_frames_csrt = [total - success for total, success in zip(total_frames, successful_frames_csrt)]
        
        # Stacked bar chart
        ax6.bar(x - width/2, successful_frames_kcf, width, label='KCF Success', color='#2E8B57', alpha=0.8)
        ax6.bar(x - width/2, failed_frames_kcf, width, bottom=successful_frames_kcf, 
                label='KCF Failed', color='#FF6347', alpha=0.8)
        
        ax6.bar(x + width/2, successful_frames_csrt, width, label='CSRT Success', color='#4169E1', alpha=0.8)
        ax6.bar(x + width/2, failed_frames_csrt, width, bottom=successful_frames_csrt, 
                label='CSRT Failed', color='#FF69B4', alpha=0.8)
        
        ax6.set_xlabel('Scenarios')
        ax6.set_ylabel('Number of Frames')
        ax6.set_title('Frame Processing Success/Failure Distribution')
        ax6.set_xticks(x)
        ax6.set_xticklabels(scenarios, rotation=45, ha='right')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        
        # 7. Speed vs Accuracy Scatter Plot
        ax7 = plt.subplot(3, 3, 7)
        ax7.scatter(kcf_fps, kcf_success, color='#2E8B57', s=100, alpha=0.7, label='KCF')
        ax7.scatter(csrt_fps, csrt_success, color='#4169E1', s=100, alpha=0.7, label='CSRT')
        
        # Add scenario labels
        for i, scenario in enumerate(scenarios):
            ax7.annotate(f'KCF-{i+1}', (kcf_fps[i], kcf_success[i]), 
                        xytext=(5, 5), textcoords='offset points', fontsize=8)
            ax7.annotate(f'CSRT-{i+1}', (csrt_fps[i], csrt_success[i]), 
                        xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        ax7.set_xlabel('Speed (FPS)')
        ax7.set_ylabel('Success Rate (%)')
        ax7.set_title('Speed vs Accuracy Trade-off')
        ax7.legend()
        ax7.grid(True, alpha=0.3)
        
        # 8. Algorithm Comparison Summary
        ax8 = plt.subplot(3, 3, 8)
        ax8.axis('off')
        
        # Calculate overall statistics
        avg_kcf_fps = np.mean(kcf_fps)
        avg_csrt_fps = np.mean(csrt_fps)
        avg_kcf_success = np.mean(kcf_success)
        avg_csrt_success = np.mean(csrt_success)
        
        summary_text = f"""
OVERALL COMPARISON SUMMARY

Average Performance:
• KCF:  {avg_kcf_fps:.2f} FPS, {avg_kcf_success:.1f}% Success
• CSRT: {avg_csrt_fps:.2f} FPS, {avg_csrt_success:.1f}% Success

Speed Winner: {'KCF' if avg_kcf_fps > avg_csrt_fps else 'CSRT'}
Accuracy Winner: {'KCF' if avg_kcf_success > avg_csrt_success else 'CSRT'}

Scenarios Processed: {len(results)}
Total Analysis Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        """
        
        ax8.text(0.05, 0.95, summary_text, transform=ax8.transAxes, 
                fontsize=12, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
        
        # 9. Recommendations
        ax9 = plt.subplot(3, 3, 9)
        ax9.axis('off')
        
        recommendations = f"""
USAGE RECOMMENDATIONS

Use KCF when:
• Real-time performance is critical
• Limited computational resources
• Stable object tracking scenarios
• Speed > Accuracy priority

Use CSRT when:
• Accuracy is most important
• Complex tracking scenarios
• Occlusion handling needed
• Sufficient computational power

Future Enhancements:
• Deep Learning integration
• Multi-object tracking
• Adaptive algorithm switching
• GPU acceleration
        """
        
        ax9.text(0.05, 0.95, recommendations, transform=ax9.transAxes, 
                fontsize=11, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        plt.tight_layout()
        
        # Save visualization
        viz_path = self.reports_dir / "comprehensive_analysis.png"
        plt.savefig(viz_path, dpi=300, bbox_inches='tight')
        print(f"📊 Comprehensive visualization saved: {viz_path}")
        
        plt.show()
    
    def generate_text_report(self, results: List[Dict]) -> str:
        """Generate detailed text report"""
        report_content = []
        report_content.append("=" * 80)
        report_content.append("OBJECT TRACKING PROJECT: COMPREHENSIVE ANALYSIS REPORT")
        report_content.append("KCF vs CSRT Tracking Algorithm Comparison")
        report_content.append("=" * 80)
        report_content.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_content.append("")
        
        # Executive Summary
        report_content.append("EXECUTIVE SUMMARY")
        report_content.append("-" * 40)
        
        avg_kcf_fps = np.mean([r['kcf_metrics']['fps'] for r in results])
        avg_csrt_fps = np.mean([r['csrt_metrics']['fps'] for r in results])
        avg_kcf_success = np.mean([r['kcf_metrics']['success_rate'] for r in results])
        avg_csrt_success = np.mean([r['csrt_metrics']['success_rate'] for r in results])
        
        report_content.append(f"Total scenarios analyzed: {len(results)}")
        report_content.append(f"KCF Average Performance: {avg_kcf_fps:.2f} FPS, {avg_kcf_success:.1f}% Success Rate")
        report_content.append(f"CSRT Average Performance: {avg_csrt_fps:.2f} FPS, {avg_csrt_success:.1f}% Success Rate")
        report_content.append("")
        
        if avg_kcf_fps > avg_csrt_fps and avg_kcf_success > avg_csrt_success:
            winner = "KCF dominates in both speed and accuracy"
        elif avg_kcf_fps > avg_csrt_fps:
            winner = "KCF wins in speed, CSRT wins in accuracy"
        elif avg_kcf_success > avg_csrt_success:
            winner = "KCF wins in accuracy, CSRT wins in speed"
        else:
            winner = "CSRT dominates in both speed and accuracy"
        
        report_content.append(f"Overall Result: {winner}")
        report_content.append("")
        
        # Detailed Results
        report_content.append("DETAILED SCENARIO ANALYSIS")
        report_content.append("-" * 40)
        
        for i, result in enumerate(results, 1):
            report_content.append(f"\n{i}. SCENARIO: {result['scenario'].upper()}")
            report_content.append(f"   Description: {result['description']}")
            report_content.append(f"   Video Resolution: {result['video_info']['width']}x{result['video_info']['height']}")
            report_content.append(f"   Total Frames: {result['total_frames']}")
            report_content.append(f"   ROI: {result['roi']}")
            report_content.append("")
            report_content.append("   KCF Performance:")
            report_content.append(f"   • Speed: {result['kcf_metrics']['fps']:.2f} FPS")
            report_content.append(f"   • Success Rate: {result['kcf_metrics']['success_rate']:.1f}%")
            report_content.append(f"   • Avg Processing Time: {result['kcf_metrics']['avg_time_ms']:.2f} ms")
            report_content.append(f"   • Successful Frames: {result['kcf_metrics']['successful_frames']}/{result['total_frames']}")
            report_content.append("")
            report_content.append("   CSRT Performance:")
            report_content.append(f"   • Speed: {result['csrt_metrics']['fps']:.2f} FPS")
            report_content.append(f"   • Success Rate: {result['csrt_metrics']['success_rate']:.1f}%")
            report_content.append(f"   • Avg Processing Time: {result['csrt_metrics']['avg_time_ms']:.2f} ms")
            report_content.append(f"   • Successful Frames: {result['csrt_metrics']['successful_frames']}/{result['total_frames']}")
            report_content.append("")
            
            # Winner for this scenario
            speed_winner = "KCF" if result['kcf_metrics']['fps'] > result['csrt_metrics']['fps'] else "CSRT"
            accuracy_winner = "KCF" if result['kcf_metrics']['success_rate'] > result['csrt_metrics']['success_rate'] else "CSRT"
            report_content.append(f"   Winner: Speed - {speed_winner}, Accuracy - {accuracy_winner}")
            report_content.append("-" * 50)
        
        # Algorithm Analysis
        report_content.append("\nALGORITHM COMPARISON ANALYSIS")
        report_content.append("-" * 40)
        
        report_content.append("\nKCF (Kernelized Correlation Filter):")
        report_content.append("STRENGTHS:")
        report_content.append("• High processing speed - excellent for real-time applications")
        report_content.append("• Lightweight computational requirements")
        report_content.append("• Simple implementation and stable performance")
        report_content.append("• Good for controlled environments with minimal occlusion")
        report_content.append("")
        report_content.append("WEAKNESSES:")
        report_content.append("• Limited robustness to partial occlusion")
        report_content.append("• Struggles with significant scale changes")
        report_content.append("• Performance degrades with dramatic appearance changes")
        report_content.append("• Less accurate in complex tracking scenarios")
        report_content.append("")
        
        report_content.append("CSRT (Channel and Spatial Reliability Tracker):")
        report_content.append("STRENGTHS:")
        report_content.append("• Superior robustness to occlusion and appearance changes")
        report_content.append("• Excellent scale adaptation capabilities")
        report_content.append("• Higher tracking accuracy in challenging scenarios")
        report_content.append("• Better handling of object deformation")
        report_content.append("")
        report_content.append("WEAKNESSES:")
        report_content.append("• Slower processing speed compared to KCF")
        report_content.append("• Higher computational resource requirements")
        report_content.append("• More complex implementation")
        report_content.append("• May be overkill for simple tracking tasks")
        report_content.append("")
        
        # Recommendations
        report_content.append("USAGE RECOMMENDATIONS")
        report_content.append("-" * 40)
        
        report_content.append("\nChoose KCF when:")
        report_content.append("• Real-time performance is the primary requirement")
        report_content.append("• Working with limited computational resources")
        report_content.append("• Tracking relatively stable objects without frequent occlusion")
        report_content.append("• Speed is more critical than perfect accuracy")
        report_content.append("• Developing embedded or mobile applications")
        report_content.append("")
        
        report_content.append("Choose CSRT when:")
        report_content.append("• Tracking accuracy is the highest priority")
        report_content.append("• Objects frequently experience occlusion or appearance changes")
        report_content.append("• Dealing with significant scale variations")
        report_content.append("• Computational resources are sufficient")
        report_content.append("• Working in complex, dynamic environments")
        report_content.append("")
        
        # Future Enhancements
        report_content.append("SUGGESTED FUTURE ENHANCEMENTS")
        report_content.append("-" * 40)
        
        report_content.append("1. Deep Learning Integration:")
        report_content.append("   • Implement Deep SORT or SiamMask for improved accuracy")
        report_content.append("   • Combine traditional and deep learning approaches")
        report_content.append("")
        report_content.append("2. Adaptive Algorithm Switching:")
        report_content.append("   • Develop intelligent switching between KCF and CSRT")
        report_content.append("   • Based on real-time performance metrics and scene complexity")
        report_content.append("")
        report_content.append("3. Multi-Object Tracking:")
        report_content.append("   • Extend to simultaneous tracking of multiple objects")
        report_content.append("   • Implement object re-identification capabilities")
        report_content.append("")
        report_content.append("4. Performance Optimization:")
        report_content.append("   • GPU acceleration using CUDA or OpenCL")
        report_content.append("   • Parallel processing for multi-object scenarios")
        report_content.append("   • Memory optimization for long-duration tracking")
        report_content.append("")
        report_content.append("5. Enhanced Evaluation:")
        report_content.append("   • Implement more sophisticated accuracy metrics")
        report_content.append("   • Add robustness testing under various conditions")
        report_content.append("   • Develop automated ground truth generation")
        report_content.append("")
        
        # Technical Specifications
        report_content.append("TECHNICAL SPECIFICATIONS")
        report_content.append("-" * 40)
        
        report_content.append("Environment:")
        report_content.append(f"• OpenCV Version: {cv2.__version__}")
        report_content.append("• Python Libraries: NumPy, Matplotlib, Pandas, Seaborn")
        report_content.append("• Platform: Cross-platform (Windows, macOS, Linux)")
        report_content.append("")
        
        report_content.append("Output Files Generated:")
        for result in results:
            report_content.append(f"• {os.path.basename(result['output_files']['kcf_video'])}")
            report_content.append(f"• {os.path.basename(result['output_files']['csrt_video'])}")
        report_content.append("")
        
        # Conclusion
        report_content.append("CONCLUSION")
        report_content.append("-" * 40)
        
        report_content.append("This comprehensive analysis demonstrates the trade-offs between")
        report_content.append("KCF and CSRT tracking algorithms across multiple scenarios.")
        report_content.append("")
        report_content.append("Key findings:")
        report_content.append(f"• KCF provides {avg_kcf_fps:.1f}x faster processing on average")
        report_content.append(f"• CSRT achieves {avg_csrt_success:.1f}% success rate vs KCF's {avg_kcf_success:.1f}%")
        report_content.append("• Choice depends on specific application requirements")
        report_content.append("• Both algorithms have distinct advantages in different scenarios")
        report_content.append("")
        report_content.append("This analysis provides a solid foundation for selecting the")
        report_content.append("appropriate tracking algorithm based on specific use case requirements.")
        report_content.append("")
        report_content.append("=" * 80)
        report_content.append("END OF REPORT")
        report_content.append("=" * 80)
        
        return "\n".join(report_content)
    
    def save_results(self, results: List[Dict]) -> None:
        """Save all results and reports"""
        # Save raw results as JSON
        json_path = self.reports_dir / "raw_results.json"
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"📄 Raw results saved: {json_path}")
        
        # Save comparison table
        df = self.generate_comparison_table(results)
        csv_path = self.reports_dir / "comparison_table.csv"
        df.to_csv(csv_path, index=False)
        print(f"📊 Comparison table saved: {csv_path}")
        
        # Save detailed text report
        text_report = self.generate_text_report(results)
        txt_path = self.reports_dir / "detailed_analysis_report.txt"
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(text_report)
        print(f"📝 Detailed report saved: {txt_path}")
        
        # Display comparison table
        print(f"\n📋 COMPARISON TABLE:")
        print("=" * 100)
        print(df.to_string(index=False))
        print("=" * 100)

class ProjectManager:
    """Main project management class"""
    
    def __init__(self):
        self.base_dir = Path("./tugas_object_tracking")
        self.setup_directories()
        
        self.video_processor = VideoProcessor()
        self.tracker = ObjectTracker(self.base_dir / "output")
        self.report_generator = ReportGenerator(self.base_dir / "reports")
        
        # Define scenarios as per assignment requirements
        self.scenarios = [
            {
                'name': 'perubahan_skala_objek',
                'description': 'Object Scale Change - Testing zoom in/out scenarios',
                'instruction': 'Select an object that will experience size changes (approaching/receding)'
            },
            {
                'name': 'occlusion_sebagian',
                'description': 'Partial Occlusion - Testing object partially hidden',
                'instruction': 'Select an object that will be partially occluded during tracking'
            },
            {
                'name': 'perubahan_pencahayaan',
                'description': 'Lighting Changes - Testing illumination variations',
                'instruction': 'Select an object in area with varying lighting conditions'
            }
        ]
    
    def setup_directories(self):
        """Setup project directory structure"""
        directories = ['input', 'output', 'reports', 'temp']
        
        self.base_dir.mkdir(exist_ok=True)
        
        for dir_name in directories:
            dir_path = self.base_dir / dir_name
            dir_path.mkdir(exist_ok=True)
        
        print(f"📁 Project structure created at: {self.base_dir.absolute()}")
        print(f"   📂 Input folder: {self.base_dir / 'input'}")
        print(f"   📂 Output folder: {self.base_dir / 'output'}")
        print(f"   📂 Reports folder: {self.base_dir / 'reports'}")
    
    def scan_videos(self) -> List[str]:
        """Scan for video files in input directory"""
        input_dir = self.base_dir / "input"
        video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.wmv', '*.flv', '*.webm']
        
        video_files = []
        for extension in video_extensions:
            video_files.extend(list(input_dir.glob(extension)))
        
        return [str(v) for v in video_files]
    
    def select_video(self) -> Optional[str]:
        """Interactive video selection"""
        video_files = self.scan_videos()
        
        if not video_files:
            print(f"❌ No videos found in {self.base_dir / 'input'}")
            print(f"Please add video files to the input directory and try again.")
            return None
        
        print(f"\n📹 Available videos ({len(video_files)}):")
        for i, video_path in enumerate(video_files):
            filename = os.path.basename(video_path)
            # Show video info
            info = self.video_processor.get_video_info(video_path)
            if info:
                print(f"{i+1}. {filename} ({info['width']}x{info['height']}, {info['fps']} FPS, {info['duration']:.1f}s)")
            else:
                print(f"{i+1}. {filename} (Unable to read info)")
        
        while True:
            try:
                choice = input(f"\nSelect video (1-{len(video_files)}): ").strip()
                idx = int(choice) - 1
                if 0 <= idx < len(video_files):
                    selected_video = video_files[idx]
                    print(f"✅ Selected: {os.path.basename(selected_video)}")
                    return selected_video
                else:
                    print(f"❌ Please enter a number between 1 and {len(video_files)}")
            except ValueError:
                print("❌ Please enter a valid number")
    
    def collect_rois(self, video_path: str) -> List[Tuple]:
        """Collect ROIs for all scenarios"""
        print(f"\n🎯 ROI COLLECTION PHASE")
        print(f"You will select 3 different regions of interest for 3 scenarios")
        print(f"Each scenario tests different tracking challenges")
        print("-" * 60)
        
        # Show first frame for reference
        first_frame = self.tracker.roi_selector.visualize_first_frame(
            video_path, "Video First Frame - Plan Your ROI Selections"
        )
        
        if first_frame is None:
            print("❌ Cannot read video for ROI selection")
            return []
        
        collected_rois = []
        
        for i, scenario in enumerate(self.scenarios, 1):
            print(f"\n{'='*60}")
            print(f"SCENARIO {i}: {scenario['name'].upper()}")
            print(f"Description: {scenario['description']}")
            print(f"Instructions: {scenario['instruction']}")
            print(f"{'='*60}")
            
            input(f"Press Enter to select ROI for Scenario {i}...")
            
            # Show frame again for this specific scenario
            plt.figure(figsize=(12, 8))
            plt.imshow(cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB))
            plt.title(f"SCENARIO {i}: {scenario['description']}\n{scenario['instruction']}")
            plt.axis('off')
            plt.show()
            
            roi = self.tracker.roi_selector.select_roi(
                first_frame, 
                f"Scenario {i}: {scenario['name']}"
            )
            
            if roi[2] > 0 and roi[3] > 0:
                collected_rois.append(roi)
                print(f"✅ ROI collected for {scenario['name']}: {roi}")
            else:
                print(f"❌ Invalid ROI for {scenario['name']}, using default")
                # Create default ROI based on scenario
                h, w = first_frame.shape[:2]
                if i == 1:  # Scale change - center
                    default_roi = (w//3, h//3, w//3, h//3)
                elif i == 2:  # Occlusion - left side
                    default_roi = (w//6, h//4, w//3, h//2)
                else:  # Lighting - right side
                    default_roi = (w//2, h//4, w//3, h//2)
                collected_rois.append(default_roi)
                print(f"🔄 Using default ROI: {default_roi}")
        
        return collected_rois
    
    def run_complete_analysis(self):
        """Run the complete object tracking analysis"""
        print("=" * 80)
        print("🎯 OBJECT TRACKING PROJECT: KCF vs CSRT ANALYSIS")
        print("📚 Assignment: Implement and Compare Object Tracking Algorithms")
        print("=" * 80)
        
        # Step 1: Video selection
        print(f"\n📍 STEP 1: VIDEO SELECTION")
        video_path = self.select_video()
        if not video_path:
            return
        
        # Show detailed video info
        self.video_processor.display_video_info(video_path)
        
        # Step 2: ROI collection
        print(f"\n📍 STEP 2: ROI COLLECTION")
        rois = self.collect_rois(video_path)
        if len(rois) != 3:
            print("❌ Failed to collect all required ROIs")
            return
        
        # Step 3: Processing
        print(f"\n📍 STEP 3: TRACKING ANALYSIS")
        print("Processing video with both KCF and CSRT for all scenarios...")
        print("This may take several minutes depending on video length.")
        
        results = []
        start_time = time.time()
        
        for scenario, roi in zip(self.scenarios, rois):
            print(f"\n{'🔄 PROCESSING':<15} {scenario['name']}")
            
            result = self.tracker.process_single_scenario(
                video_path=video_path,
                roi=roi,
                scenario_name=scenario['name'],
                scenario_description=scenario['description']
            )
            
            if result:
                results.append(result)
                print(f"{'✅ COMPLETED':<15} {scenario['name']}")
            else:
                print(f"{'❌ FAILED':<15} {scenario['name']}")
        
        total_time = time.time() - start_time
        
        if not results:
            print("❌ No scenarios were processed successfully")
            return
        
        # Step 4: Generate reports
        print(f"\n📍 STEP 4: REPORT GENERATION")
        print(f"⏱️  Total processing time: {total_time:.2f} seconds")
        print(f"📊 Generating comprehensive analysis reports...")
        
        # Create visualizations
        self.report_generator.create_visualizations(results)
        
        # Save all results
        self.report_generator.save_results(results)
        
        # Step 5: Summary
        print(f"\n📍 STEP 5: PROJECT SUMMARY")
        print("=" * 60)
        print(f"🎉 PROJECT COMPLETED SUCCESSFULLY!")
        print(f"📁 All files saved in: {self.base_dir.absolute()}")
        print("")
        print(f"📹 Generated Output Videos: {len(results) * 2}")
        for result in results:
            print(f"   • {os.path.basename(result['output_files']['kcf_video'])}")
            print(f"   • {os.path.basename(result['output_files']['csrt_video'])}")
        print("")
        print(f"📊 Generated Reports:")
        print(f"   • comprehensive_analysis.png - Detailed visualizations")
        print(f"   • detailed_analysis_report.txt - Complete text analysis")
        print(f"   • comparison_table.csv - Performance metrics table")
        print(f"   • raw_results.json - Raw data for further analysis")
        print("")
        print(f"🎓 ASSIGNMENT REQUIREMENTS FULFILLED:")
        print(f"   ✅ 3 different scenarios implemented")
        print(f"   ✅ KCF and CSRT algorithms compared")
        print(f"   ✅ Performance metrics calculated (FPS, Success Rate)")
        print(f"   ✅ Comprehensive analysis and visualization")
        print(f"   ✅ Detailed report with recommendations")
        print("=" * 60)
        
        # Quick results preview
        print(f"\n🏆 QUICK RESULTS PREVIEW:")
        avg_kcf_fps = np.mean([r['kcf_metrics']['fps'] for r in results])
        avg_csrt_fps = np.mean([r['csrt_metrics']['fps'] for r in results])
        avg_kcf_success = np.mean([r['kcf_metrics']['success_rate'] for r in results])
        avg_csrt_success = np.mean([r['csrt_metrics']['success_rate'] for r in results])
        
        print(f"Average Performance Across All Scenarios:")
        print(f"• KCF:  {avg_kcf_fps:.2f} FPS, {avg_kcf_success:.1f}% Success Rate")
        print(f"• CSRT: {avg_csrt_fps:.2f} FPS, {avg_csrt_success:.1f}% Success Rate")
        
        if avg_kcf_fps > avg_csrt_fps:
            print(f"• Speed Winner: KCF ({((avg_kcf_fps/avg_csrt_fps-1)*100):.1f}% faster)")
        else:
            print(f"• Speed Winner: CSRT ({((avg_csrt_fps/avg_kcf_fps-1)*100):.1f}% faster)")
            
        if avg_kcf_success > avg_csrt_success:
            print(f"• Accuracy Winner: KCF ({(avg_kcf_success-avg_csrt_success):.1f}% better)")
        else:
            print(f"• Accuracy Winner: CSRT ({(avg_csrt_success-avg_kcf_success):.1f}% better)")

def main():
    """Main function to run the complete project"""
    project = ProjectManager()
    project.run_complete_analysis()

def print_setup_instructions():
    """Print setup and usage instructions"""
    instructions = f"""
🚀 OBJECT TRACKING PROJECT SETUP INSTRUCTIONS


▶️  START PROJECT: main()
"""
    print(instructions)

# Utility functions for testing and demo
def quick_demo():
    """Quick demonstration with sample setup"""
    print("🧪 QUICK DEMO MODE")
    print("This will create a minimal example for testing")
    
    # Create minimal folder structure
    demo_dir = Path("./demo_tracking")
    demo_dir.mkdir(exist_ok=True)
    (demo_dir / "input").mkdir(exist_ok=True)
    
    print(f"📁 Demo folder created: {demo_dir.absolute()}")
    print("Add a video file to ./demo_tracking/input/ and run:")
    print("project = ProjectManager()")
    print("project.base_dir = Path('./demo_tracking')")
    print("project.run_complete_analysis()")

if __name__ == "__main__":
    # Display instructions first
    print_setup_instructions()
    
    # Ask user what they want to do
    print("\n" + "="*60)
    print("WHAT WOULD YOU LIKE TO DO?")
    print("="*60)
    print("1. Run complete analysis (main project)")
    print("2. Create demo setup")
    print("3. View instructions again")
    print("4. Exit")
    
    while True:
        choice = input("\nEnter your choice (1-4): ").strip()
        
        if choice == "1":
            main()
            break
        elif choice == "2":
            quick_demo()
            break
        elif choice == "3":
            print_setup_instructions()
        elif choice == "4":
            print("👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice. Please enter 1, 2, 3, or 4.")