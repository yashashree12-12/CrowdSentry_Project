import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from scipy.ndimage import gaussian_filter
from collections import deque
import os
import uuid
import base64
import subprocess
import logging
import time

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- SETTINGS ---
CONFIDENCE_THRESHOLD = 0.65 # MODIFIED: Increased from 0.50 to reduce false positives
CELL_DENSITY_THRESHOLD = 6
UNSAFE_DURATION = 1.5
GRID_MIN = 3
GRID_MAX = 8
DEFAULT_GRID = 4
GRID_SCALE_FACTOR = 1.5
PREDICTION_HORIZON_SECONDS = 60
PREDICTION_HISTORY_FRAMES = 45

# --- LOAD MODELS (loaded once) ---
logger.info("Loading YOLO model...")
MODEL_PATH = "best.pt"
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = "best.pt"
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("YOLO model not found.")
model = YOLO(MODEL_PATH)

# --- HELPER FUNCTIONS ---
def create_smooth_heatmap_overlay(grid_counts, width, height, grid_rows, grid_cols, is_prediction=False):
    max_val = np.max(grid_counts)
    if max_val == 0:
        if is_prediction:
            base_color = np.full((height, width, 3), (150, 0, 0), dtype=np.uint8)
            return cv2.GaussianBlur(base_color, (31, 31), 0)
        return np.zeros((height, width, 3), dtype=np.uint8)
    blocky_heatmap = cv2.resize(grid_counts.astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST)
    kernel_size = max(5, int(width / grid_cols // 2) * 2 + 1)
    blurred_heatmap = cv2.GaussianBlur(blocky_heatmap, (kernel_size, kernel_size), 0)
    norm_heatmap = cv2.normalize(blurred_heatmap, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    return cv2.applyColorMap(norm_heatmap, cv2.COLORMAP_JET)

def get_zone_name(gx, gy, grid_size):
    row_pos = "Top" if gy < grid_size / 3 else "Bottom" if gy >= grid_size * 2 / 3 else "Middle"
    col_pos = "Left" if gx < grid_size / 3 else "Right" if gx >= grid_size * 2 / 3 else "Center"
    if row_pos == "Middle" and col_pos == "Center": return "Central Area"
    return f"{row_pos}-{col_pos} Zone"

# --- NEW: CLASS FOR REAL-TIME STREAM PROCESSING ---
# This class holds the state for a single live stream (tracker, history, etc.)
class LiveStreamProcessor:
    def __init__(self):
        self.tracker = DeepSort(max_age=30)
        self.track_history = {}
        self.unsafe_active = {}
        self.GRID_SIZE = DEFAULT_GRID # Start with a default
        self.frame_idx = 0
        self.last_grid_calc_time = 0

    def analyze_frame(self, frame):
        self.frame_idx += 1
        frame_h, frame_w, _ = frame.shape
        video_fps = 25.0 # Assume a standard FPS for live streams

        # --- Dynamic Grid Calculation (run periodically for live streams) ---
        if time.time() - self.last_grid_calc_time > 10: # Recalculate every 10 seconds
            self.last_grid_calc_time = time.time()
            results = model(frame, verbose=False)[0]
            person_heights = [b.xyxy[0][3] - b.xyxy[0][1] for b in results.boxes if b.conf > CONFIDENCE_THRESHOLD and model.names[int(b.cls)] == "person"]
            if person_heights:
                avg_h = np.mean(person_heights)
                raw_grid = int(frame_h / (avg_h * GRID_SCALE_FACTOR + 1e-8))
                self.GRID_SIZE = max(GRID_MIN, min(raw_grid, GRID_MAX))
                logger.info(f"[Live] Grid updated to: {self.GRID_SIZE}x{self.GRID_SIZE}")

        # --- Detection and Tracking ---
        results = model(frame, verbose=False)[0]
        detections = [(list(map(int, b.xyxy[0].cpu().numpy())), float(b.conf), "person") for b in results.boxes if b.conf > CONFIDENCE_THRESHOLD and model.names[int(b.cls)] == "person"]
        tracks = self.tracker.update_tracks(detections, frame=frame)
        frame_tracks = [tr for tr in tracks if tr.is_confirmed()]
        
        vis = frame.copy()
        
        # --- Grid, Heatmap, and Alert Logic ---
        cell_w, cell_h = max(1, frame_w // self.GRID_SIZE), max(1, frame_h // self.GRID_SIZE)
        grid_counts = np.zeros((self.GRID_SIZE, self.GRID_SIZE), dtype=int)
        for tr in frame_tracks:
            x1, y1, x2, y2 = map(int, tr.to_tlbr())
            cx, cy = (x1 + x2) // 2, y2
            if 0 <= cx < frame_w and 0 <= cy < frame_h:
                gx, gy = min(cx // cell_w, self.GRID_SIZE - 1), min(cy // cell_h, self.GRID_SIZE - 1)
                grid_counts[gy, gx] += 1
        
        heatmap_overlay = create_smooth_heatmap_overlay(grid_counts, frame_w, frame_h, self.GRID_SIZE, self.GRID_SIZE)
        cv2.addWeighted(heatmap_overlay, 0.4, vis, 0.6, 0, vis)
        
        live_alerts = []
        for gy in range(self.GRID_SIZE):
            for gx in range(self.GRID_SIZE):
                x1, y1 = gx * cell_w, gy * cell_h
                count = int(grid_counts[gy, gx])
                is_unsafe = count >= CELL_DENSITY_THRESHOLD
                
                if is_unsafe:
                    if (gx, gy) not in self.unsafe_active:
                        self.unsafe_active[(gx, gy)] = self.frame_idx
                        # Create an alert the moment it becomes unsafe
                        live_alerts.append({
                            "id": f"live-{gx}-{gy}",
                            "type": "High Risk Detected",
                            "message": f"Congestion in {get_zone_name(gx, gy, self.GRID_SIZE)} (Grid {gx},{gy})"
                        })
                elif (gx, gy) in self.unsafe_active:
                    del self.unsafe_active[(gx, gy)] # Zone is no longer unsafe
                
                color = (0, 0, 255) if is_unsafe else (0, 200, 0)
                cv2.rectangle(vis, (x1, y1), (x1 + cell_w, y1 + cell_h), color, 1)
                cv2.putText(vis, str(count), (x1 + 5, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # --- Drawing Logic (Boxes, Arrows) ---
        current_track_ids = set()
        for tr in frame_tracks:
            if tr.track_id is not None:
                current_track_ids.add(tr.track_id)
                x1, y1, x2, y2 = map(int, tr.to_tlbr())
                
                if tr.get_det_conf() is not None:
                    confidence = tr.get_det_conf()
                    label = f"P: {confidence:.2f}"
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    cv2.rectangle(vis, (x1, y1 - h - 10), (x1 + w, y1 - 5), (0, 255, 0), cv2.FILLED)
                    cv2.putText(vis, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                center_x = (x1 + x2) // 2
                center_y = y2
                
                if tr.track_id not in self.track_history: self.track_history[tr.track_id] = deque(maxlen=15)
                self.track_history[tr.track_id].append((center_x, center_y))
                
                if len(self.track_history[tr.track_id]) > 10:
                    history = self.track_history[tr.track_id]
                    dx = history[-1][0] - history[0][0]
                    dy = history[-1][1] - history[0][1]
                    magnitude = np.sqrt(dx**2 + dy**2)
                    if magnitude > 5:
                        norm_dx, norm_dy = dx / magnitude, dy / magnitude
                        end_point = (center_x + int(norm_dx * 15), center_y + int(norm_dy * 15))
                        cv2.arrowedLine(vis, (center_x, center_y), end_point, (255, 255, 0), 2, tipLength=0.5)

        for track_id in list(self.track_history.keys()):
            if track_id not in current_track_ids: del self.track_history[track_id]

        total_count = len(frame_tracks)
        cv2.putText(vis, f"Total Count: {total_count}", (40, frame_h - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,0), 6)
        cv2.putText(vis, f"Total Count: {total_count}", (40, frame_h - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,255), 2)
        
        analysis_data = {
            "total_count": total_count,
            "alerts": live_alerts
        }

        return vis, analysis_data


# --- EXISTING BATCH PROCESSING FUNCTION ---
def process_video(video_in_path: str):
    cap = cv2.VideoCapture(video_in_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_in_path}")

    video_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    all_person_heights = []
    for _ in range(int(video_fps * 3)):
        ret, frame = cap.read()
        if not ret: break
        results = model(frame, verbose=False)[0]
        for box in results.boxes:
            if box.conf[0] > CONFIDENCE_THRESHOLD and model.names[int(box.cls[0])] == "person":
                _, y1, _, y2 = box.xyxy[0].cpu().numpy()
                all_person_heights.append(y2 - y1)

    if all_person_heights:
        avg_h = float(np.mean(all_person_heights))
        raw_grid = int(frame_h / (avg_h * GRID_SCALE_FACTOR + 1e-8))
        GRID_SIZE = max(GRID_MIN, min(raw_grid, GRID_MAX))
    else:
        GRID_SIZE = DEFAULT_GRID
    
    logger.info(f"Dynamic grid size calculated: {GRID_SIZE}x{GRID_SIZE}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    unique_id = uuid.uuid4().hex
    video_out_path = os.path.join("outputs", f"output_{unique_id}.mp4")
    heatmap_out_path = os.path.join("outputs", f"heatmap_{unique_id}.png")
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(video_out_path, fourcc, video_fps, (frame_w, frame_h))
    
    heatmap_acc = np.zeros((frame_h, frame_w), dtype=np.float32)
    unsafe_active = {}
    unsafe_events = []
    people_counts_per_frame = []
    grid_history = deque(maxlen=PREDICTION_HISTORY_FRAMES)
    track_history = {}
    frame_idx = 0
    
    # Use a fresh tracker instance for each batch job
    batch_tracker = DeepSort(max_age=30)

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame_idx += 1
        
        results = model(frame, verbose=False)[0]
        detections = [(list(map(int, b.xyxy[0].cpu().numpy())), float(b.conf), "person") for b in results.boxes if b.conf > CONFIDENCE_THRESHOLD and model.names[int(b.cls)] == "person"]
        
        tracks = batch_tracker.update_tracks(detections, frame=frame)
        frame_tracks = [tr for tr in tracks if tr.is_confirmed()]
        people_counts_per_frame.append(len(frame_tracks))
        
        vis = frame.copy()
        
        cell_w, cell_h = max(1, frame_w // GRID_SIZE), max(1, frame_h // GRID_SIZE)
        grid_counts = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)
        for tr in frame_tracks:
            x1, y1, x2, y2 = map(int, tr.to_tlbr())
            cx, cy = (x1 + x2) // 2, y2
            if 0 <= cx < frame_w and 0 <= cy < frame_h:
                gx, gy = min(cx // cell_w, GRID_SIZE - 1), min(cy // cell_h, GRID_SIZE - 1)
                grid_counts[gy, gx] += 1
                heatmap_acc[cy, cx] += 1.0

        grid_history.append(grid_counts)
        heatmap_overlay = create_smooth_heatmap_overlay(grid_counts, frame_w, frame_h, GRID_SIZE, GRID_SIZE)
        cv2.addWeighted(heatmap_overlay, 0.4, vis, 0.6, 0, vis)

        for gy in range(GRID_SIZE):
            for gx in range(GRID_SIZE):
                x1, y1 = gx * cell_w, gy * cell_h
                count = int(grid_counts[gy, gx])
                is_unsafe = count >= CELL_DENSITY_THRESHOLD
                
                if is_unsafe:
                    if (gx, gy) not in unsafe_active: unsafe_active[(gx, gy)] = frame_idx
                elif (gx, gy) in unsafe_active:
                    start_f = unsafe_active.pop((gx, gy))
                    if (frame_idx - start_f) / video_fps >= UNSAFE_DURATION:
                        unsafe_events.append(((gx, gy), start_f / video_fps, frame_idx / video_fps))
                
                color = (0, 0, 255) if is_unsafe else (0, 200, 0)
                cv2.rectangle(vis, (x1, y1), (x1 + cell_w, y1 + cell_h), color, 1)
                cv2.putText(vis, str(count), (x1 + 5, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        current_track_ids = set()
        for tr in frame_tracks:
            if tr.track_id is not None:
                current_track_ids.add(tr.track_id)
                x1, y1, x2, y2 = map(int, tr.to_tlbr())
                if tr.get_det_conf() is not None:
                    confidence = tr.get_det_conf()
                    label = f"P: {confidence:.2f}"
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    cv2.rectangle(vis, (x1, y1 - h - 10), (x1 + w, y1 - 5), (0, 255, 0), cv2.FILLED)
                    cv2.putText(vis, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                center_x, center_y = (x1 + x2) // 2, y2
                if tr.track_id not in track_history: track_history[tr.track_id] = deque(maxlen=15)
                track_history[tr.track_id].append((center_x, center_y))
                if len(track_history[tr.track_id]) > 10:
                    history = track_history[tr.track_id]
                    dx, dy = history[-1][0] - history[0][0], history[-1][1] - history[0][1]
                    magnitude = np.sqrt(dx**2 + dy**2)
                    if magnitude > 5:
                        norm_dx, norm_dy = dx / magnitude, dy / magnitude
                        end_point = (center_x + int(norm_dx * 15), center_y + int(norm_dy * 15))
                        cv2.arrowedLine(vis, (center_x, center_y), end_point, (255, 255, 0), 2, tipLength=0.5)
        for track_id in list(track_history.keys()):
            if track_id not in current_track_ids: del track_history[track_id]
        
        total_count = len(frame_tracks)
        cv2.putText(vis, f"Total Count: {total_count}", (40, frame_h - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,0), 6)
        cv2.putText(vis, f"Total Count: {total_count}", (40, frame_h - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,255), 2)
        out.write(vis)

    cap.release()
    out.release()
    logger.info(f"Raw video processing complete. Saved to {video_out_path}")

    temp_video_path = video_out_path.replace(".mp4", "_temp.mp4")
    os.rename(video_out_path, temp_video_path)
    logger.info("Running ffmpeg to optimize video for web streaming...")
    try:
        ffmpeg_command = ["ffmpeg","-y","-i",temp_video_path,"-c:v","libx264","-preset","veryfast","-pix_fmt","yuv420p","-movflags","+faststart",video_out_path]
        subprocess.run(ffmpeg_command, check=True, capture_output=True, text=True)
        logger.info("Video re-encoded and optimized successfully.")
        os.remove(temp_video_path)
    except Exception as e:
        logger.error(f"FFmpeg failed: {e}")
        os.rename(temp_video_path, video_out_path)

    people_count_by_second = []
    if people_counts_per_frame and video_fps > 0:
        for i in range(0, len(people_counts_per_frame), int(video_fps)):
            chunk = people_counts_per_frame[i:i + int(video_fps)]
            if chunk: people_count_by_second.append({"second": i // int(video_fps), "count": round(np.mean(chunk), 2)})

    for (gx, gy), start_f in list(unsafe_active.items()):
        if (frame_idx - start_f) / video_fps >= UNSAFE_DURATION:
            unsafe_events.append(((gx, gy), start_f / video_fps, frame_idx / video_fps))

    def predict_future_heatmap(historical_grids: deque, grid_shape: tuple, fps: float):
        if len(historical_grids) < PREDICTION_HISTORY_FRAMES: return None
        history_array = np.array(list(historical_grids))
        velocities = np.diff(history_array, axis=0).mean(axis=0)
        last_known_grid = historical_grids[-1]
        amplification_factor = 1.5
        frames_to_predict = int(PREDICTION_HORIZON_SECONDS * fps)
        predicted_grid = last_known_grid + (velocities * amplification_factor * frames_to_predict)
        predicted_grid[predicted_grid < 0] = 0
        high_risk_zones = [[r, c] for r in range(grid_shape[0]) for c in range(grid_shape[1]) if predicted_grid[r, c] >= CELL_DENSITY_THRESHOLD]
        return {"prediction_horizon": f"{PREDICTION_HORIZON_SECONDS}s", "high_risk_zones": high_risk_zones, "expected_max_density": int(np.max(predicted_grid)), "predicted_grid_counts": predicted_grid}

    prediction_results = predict_future_heatmap(grid_history, (GRID_SIZE, GRID_SIZE), video_fps)
    final_prediction_data = {
        "prediction_horizon": f"{PREDICTION_HORIZON_SECONDS}s",
        "high_risk_zones": [],
        "expected_risk_level": "Low",
        "expected_max_density": 0,
        "heatmap_prediction_b64": None
    }
    predicted_grid_for_heatmap = np.zeros((GRID_SIZE, GRID_SIZE))

    if prediction_results:
        # --- FIX: Pop the non-serializable numpy array before updating the dictionary ---
        # This removes the data type that causes the server to crash.
        predicted_grid_for_heatmap = prediction_results.pop("predicted_grid_counts", predicted_grid_for_heatmap)
        final_prediction_data.update(prediction_results)

    predicted_heatmap_img = create_smooth_heatmap_overlay(predicted_grid_for_heatmap, frame_w, frame_h, GRID_SIZE, GRID_SIZE, is_prediction=True)
    _, buffer = cv2.imencode('.png', predicted_heatmap_img)
    final_prediction_data["heatmap_prediction_b64"] = base64.b64encode(buffer).decode('utf-8')

    if np.any(heatmap_acc):
        heatmap_blurred = gaussian_filter(heatmap_acc, sigma=20)
        vmax = np.percentile(heatmap_blurred, 99.9)
        if vmax > 0:
            hm_norm = (255 * np.clip(heatmap_blurred, 0, vmax) / vmax).astype(np.uint8)
            hm_color = cv2.applyColorMap(hm_norm, cv2.COLORMAP_JET)
            cv2.imwrite(heatmap_out_path, hm_color)
    
    unsafe_report = [{"id": f"unsafe-{i}", "type": "High Risk Event", "message": f"High density in {get_zone_name(gx, gy, GRID_SIZE)} (Grid {gx},{gy}) from {start_t:.1f}s to {end_t:.1f}s"} for i, ((gx, gy), start_t, end_t) in enumerate(unsafe_events)]
    
    summary = {
        "max_people_detected": max(people_counts_per_frame) if people_counts_per_frame else 0,
        "avg_people_detected": np.mean(people_counts_per_frame) if people_counts_per_frame else 0
    }
    
    return {
        "processed_video_url": video_out_path.replace("\\", "/"),
        "heatmap_image_url": heatmap_out_path.replace("\\", "/"),
        "alerts": unsafe_report,
        "summary": summary,
        "prediction": final_prediction_data,
        "people_count_by_second": people_count_by_second
    }



