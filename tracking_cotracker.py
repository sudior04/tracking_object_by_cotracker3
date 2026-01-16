import cv2
import time
import json
import numpy as np
from datetime import datetime
import torch
import sys
import traceback

# Setup moi truong
CAM_INDEX = 0
WINDOW_LEN = 16              # CoTracker3 Online window length (default 16)
MIN_FRAMES_FOR_INIT = 16     # Can it nhat 16 frames de khoi tao
MOVEMENT_THRESHOLD = 2.0     # Nguong di chuyen (pixels)
SMOOTHING = 0.5              

print("Khởi tạo môi trường...")

# Su dung gpu, neu khong co thi dung cpu
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Sử dụng: {device}")

# Load CoTracker3
print("Loading CoTracker")
try:
    cotracker = torch.hub.load("facebookresearch/co-tracker", "cotracker3_online")
    cotracker = cotracker.to(device)
    cotracker.eval()
    print("CoTracker3 loaded.")
except Exception as e:
    print("Error loading CoTracker: ", e)
    traceback.print_exc()
    sys.exit(1)

# Bien tracking
selected_points = []
video_frames = []      # Luu frames RGB cho tracking
is_tracking = False
is_tracking_initialized = False
prev_positions = None  
velocities = None
movement_threshold = MOVEMENT_THRESHOLD
frame_count = 0

# Bien cho ROI selection
roi_start_point = None
roi_end_point = None
roi_rect = None  # (x, y, w, h)
is_selecting_roi = False
is_drawing_roi = False

# Chon diem tren frame
def on_mouse(event, x, y, flags, param):
    global selected_points, is_tracking, is_tracking_initialized, prev_positions, velocities, video_frames, frame_count
    global roi_start_point, roi_end_point, roi_rect, is_selecting_roi, is_drawing_roi
    
    if event == cv2.EVENT_LBUTTONDOWN:
        if not is_tracking:
            if is_selecting_roi:
                roi_start_point = (int(x), int(y))
                is_drawing_roi = True
            else:
                selected_points.append((int(x), int(y)))
                print(f"Đã chọn điểm: {(x,y)}  — Tổng: {len(selected_points)} điểm (Nhấn 's' để chọn vùng ROI hoặc SPACE để bắt đầu tracking)")
    
    elif event == cv2.EVENT_MOUSEMOVE:
        if is_drawing_roi and roi_start_point is not None:
            roi_end_point = (int(x), int(y))
    
    elif event == cv2.EVENT_LBUTTONUP:
        if is_drawing_roi and roi_start_point is not None:
            roi_end_point = (int(x), int(y))
            is_drawing_roi = False
            
            x1, y1 = roi_start_point
            x2, y2 = roi_end_point
            rx = min(x1, x2)
            ry = min(y1, y2)
            rw = abs(x2 - x1)
            rh = abs(y2 - y1)
            
            if rw > 10 and rh > 10:
                roi_rect = (rx, ry, rw, rh)
                print(f"Đã chọn vùng ROI: ({rx}, {ry}, {rw}, {rh})")
                print(f"Nhấn SPACE để bắt đầu tracking với vùng đã chọn")
                is_selecting_roi = False
            else:
                print("Vùng ROI quá nhỏ, vui lòng chọn lại")
                roi_start_point = None
                roi_end_point = None

# Ham phan tich huong di chuyen
def analyze_movement_direction(dx, dy, dist):
    if dist < MOVEMENT_THRESHOLD:
        return "", "", "Đứng yên"
    
    # Phan tich huong ngang (trai/phai)
    mo_ta_ngang = ""
    if abs(dx) > 0.5:  # Co di chuyen ngang
        if dx > 0:
            mo_ta_ngang = f"→ Phải: {abs(dx):.1f}px"
        else:
            mo_ta_ngang = f"← Trái: {abs(dx):.1f}px"
    
    # Phan tich huong doc (len/xuong)
    mo_ta_doc = ""
    if abs(dy) > 0.5:  # Co di chuyen doc
        if dy > 0:
            mo_ta_doc = f"↓ Xuống: {abs(dy):.1f}px"
        else:
            mo_ta_doc = f"↑ Lên: {abs(dy):.1f}px"
    
    # Ket hop thanh mo ta day du
    parts = []
    if mo_ta_ngang:
        parts.append(mo_ta_ngang)
    if mo_ta_doc:
        parts.append(mo_ta_doc)
    
    if parts:
        mo_ta_day_du = " | ".join(parts)
    else:
        mo_ta_day_du = "Di chuyển nhỏ"
    
    return mo_ta_ngang, mo_ta_doc, mo_ta_day_du


def frames_to_video_tensor(frames_list, roi=None):
    """
    Convert frames to tensor, optionally crop to ROI
    roi: tuple (x, y, w, h) if provided
    """
    if roi is not None:
        x, y, w, h = roi
        # Crop all frames to ROI
        cropped_frames = [frame[y:y+h, x:x+w] for frame in frames_list]
        arr = np.stack(cropped_frames)  # shape [T, H_roi, W_roi, 3]
    else:
        arr = np.stack(frames_list)  # shape [T, H, W, 3]
    
    tensor = torch.from_numpy(arr).float()  # values 0..255
    tensor = tensor.permute(0, 3, 1, 2)  # [T, 3, H, W]
    tensor = tensor.unsqueeze(0).to(device)  # [1, T, 3, H, W]
    return tensor

# According to the online API for this conversation, queries shape = [1, N, 3], each = [0.0, x, y]
def build_queries_tensor(points, roi=None):
    """
    Build queries tensor, adjusting coordinates if ROI is provided
    roi: tuple (x, y, w, h) if provided
    """
    if len(points) == 0:
        return None
    arr = []
    for (x, y) in points:
        if roi is not None:
            # Adjust coordinates relative to ROI
            rx, ry, _, _ = roi
            x_rel = float(x - rx)
            y_rel = float(y - ry)
            arr.append([0.0, x_rel, y_rel])
        else:
            arr.append([0.0, float(x), float(y)])
    q = torch.tensor([arr], dtype=torch.float32, device=device)  # [1, N, 3]
    return q

# Safe function to call cotracker with checks
def call_cotracker_first_step(video_tensor, queries):
    # video_tensor: [1, 3, 3, H, W] or [1, T, 3, H, W] with T==3
    # queries: [1, N, 3]
    with torch.no_grad():
        return cotracker(video_chunk=video_tensor, is_first_step=True, queries=queries, grid_size=0)

def call_cotracker_step(video_tensor):
    with torch.no_grad():
        return cotracker(video_chunk=video_tensor, is_first_step=False, grid_size=0)

# Start camera
cap = cv2.VideoCapture(CAM_INDEX)
# cap.set(cv2.CAP_PROP_FRAME_WIDTH, 12)   # đặt rộng 1280 pixels
# cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 7)   # đặt cao 720 pixels
if not cap.isOpened():
    print("Lỗi khi mở camera")
    sys.exit(1)

cv2.namedWindow("CoTracker - Click to select points")
cv2.setMouseCallback("CoTracker - Click to select points", on_mouse)
print("- Nhấn 's' để chọn vùng ROI (sau khi chọn điểm)")
print("- Nhấn 'r' để reset và chọn lại")
print("- Nhấn 'q' để thoát")

try:
    while True:
        ret, frame_bgr = cap.read()

        if not ret:
            print("Không đọc được frame từ camera. Dừng.")
            break

        # Keep frame buffer for tracking
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if is_tracking:
            video_frames.append(frame_rgb)
            frame_count += 1
            # Keep buffer size reasonable (2x window for sliding window)
            if len(video_frames) > WINDOW_LEN * 2:
                video_frames.pop(0)

        display = frame_bgr.copy()

        # Ve diem da chon (chi khi chua tracking)
        if not is_tracking:
            for idx, (px, py) in enumerate(selected_points):
                cv2.circle(display, (px, py), 5, (0, 255, 255), -1)  # Yellow
                cv2.putText(display, f"P{idx}", (px + 6, py + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        
        # Ve ROI neu da chon
        if roi_rect is not None:
            rx, ry, rw, rh = roi_rect
            cv2.rectangle(display, (rx, ry), (rx + rw, ry + rh), (0, 255, 0), 2)
            cv2.putText(display, "ROI", (rx, ry - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Ve ROI dang ve
        if is_drawing_roi and roi_start_point is not None and roi_end_point is not None:
            cv2.rectangle(display, roi_start_point, roi_end_point, (255, 0, 0), 2)
        
        # Show instruction overlay when selecting ROI
        if is_selecting_roi:
            cv2.putText(display, "Keo chuot de chon vung ROI", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        # Show instruction overlay when points selected but not tracking
        elif len(selected_points) > 0 and not is_tracking:
            if roi_rect is None:
                cv2.putText(display, f"Da chon {len(selected_points)} diem - Nhan 's' de chon ROI hoac SPACE de tracking", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            else:
                cv2.putText(display, f"Da chon {len(selected_points)} diem va ROI - Nhan SPACE de bat dau tracking", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # If we are in tracking mode and have at least MIN_FRAMES_FOR_INIT frames
        if is_tracking and len(selected_points) > 0:
            if len(video_frames) < MIN_FRAMES_FOR_INIT:
                cv2.putText(display, f"Thu thap frames... ({len(video_frames)}/{MIN_FRAMES_FOR_INIT})", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            else:
                # For init: use first WINDOW_LEN frames
                # For tracking: use latest WINDOW_LEN frames
                if not is_tracking_initialized:
                    frames_to_use = video_frames[:WINDOW_LEN]
                else:
                    frames_to_use = video_frames[-WINDOW_LEN:]
                try:
                    video_tensor = frames_to_video_tensor(frames_to_use, roi=roi_rect)  # [1, T, 3, H, W]
                except Exception as e:
                    print("Lỗi khi chuyển frame -> tensor:", e)
                    traceback.print_exc()
                    continue

                # INIT step
                if not is_tracking_initialized:
                    queries = build_queries_tensor(selected_points, roi=roi_rect)  # [1, N, 3]
                    if queries is None:
                        print("Không có điểm để init.")
                    else:
                        # Debug shapes
                        print("DEBUG INIT: video_tensor.shape=", tuple(video_tensor.shape),
                              "queries.shape=", tuple(queries.shape))
                        try:
                            _ = call_cotracker_first_step(video_tensor, queries)
                            is_tracking_initialized = True
                            prev_positions = [(float(x), float(y)) for (x, y) in selected_points]
                            velocities = [(0.0, 0.0) for _ in selected_points]
                            print("CoTracker initialized. Bắt đầu tracking...")
                        except Exception as e:
                            print("Lỗi khi init CoTracker:", e)
                            traceback.print_exc()
                else:
                    try:
                        result = call_cotracker_step(video_tensor)
                        pred_tracks = None
                        pred_visibility = None
                        if isinstance(result, tuple) or isinstance(result, list):
                            if len(result) >= 1:
                                pred_tracks = result[0]
                            if len(result) >= 2:
                                pred_visibility = result[1]
                        else:
                            # some versions might return single object
                            pred_tracks = result

                        # Safety: ensure pred_tracks is a tensor and non-empty
                        if pred_tracks is None:
                            print("DEBUG: pred_tracks is None -> skip frame")
                        else:
                            if not torch.is_tensor(pred_tracks):
                                # try to access attribute
                                try:
                                    pred_tracks = torch.tensor(pred_tracks).to(device)
                                except Exception:
                                    # if cannot convert, skip
                                    print("DEBUG: pred_tracks not tensor and can't convert -> skip")
                                    pred_tracks = None

                        if pred_tracks is None:
                            # draw original selected points while waiting
                            for (px, py) in selected_points:
                                cv2.circle(display, (int(px), int(py)), 6, (255, 255, 0), 2)
                        else:
                            # Check shapes to find indices: pred_tracks expected dim: [B=1, num_q, T, 2] or [1, T, num_q, 2]
                            shape = tuple(pred_tracks.shape)
                            # print("DEBUG pred_tracks.shape =", shape)
                            if len(shape) == 4:
                                # CoTracker3 returns [B, T, N, 2] or [B, N, T, 2]
                                # Check which dimension matches our query count
                                num_points = len(selected_points)
                                tracks_np = pred_tracks.cpu().numpy()
                                
                                if shape[2] == num_points:  # [1, T, N, 2]
                                    last_idx = shape[1] - 1  # last time index
                                    current_positions = []
                                    for qi in range(num_points):
                                        x = float(tracks_np[0, last_idx, qi, 0])
                                        y = float(tracks_np[0, last_idx, qi, 1])
                                        current_positions.append((x, y))
                                elif shape[1] == num_points:  # [1, N, T, 2]
                                    last_idx = shape[2] - 1  # last time index
                                    current_positions = []
                                    for qi in range(num_points):
                                        x = float(tracks_np[0, qi, last_idx, 0])
                                        y = float(tracks_np[0, qi, last_idx, 1])
                                        current_positions.append((x, y))
                                else:
                                    # fallback
                                    current_positions = [tuple(map(float, p)) for p in selected_points]
                            else:
                                # unexpected shape; fallback
                                current_positions = [tuple(map(float, p)) for p in selected_points]

                            n_expected = len(selected_points)
                            if len(current_positions) != n_expected:
                                # truncate or pad with original selected points
                                min_n = min(len(current_positions), n_expected)
                                current_positions = current_positions[:min_n]
                                # if fewer, pad with last known
                                while len(current_positions) < n_expected:
                                    current_positions.append(tuple(map(float, selected_points[len(current_positions)])))

                            # Adjust positions back to original frame coordinates if ROI is used
                            if roi_rect is not None:
                                rx, ry, _, _ = roi_rect
                                current_positions = [(x + rx, y + ry) for (x, y) in current_positions]

                            # Draw and calculate movement
                            for idx, (cx, cy) in enumerate(current_positions):
                                cv2.circle(display, (int(round(cx)), int(round(cy))), 6, (0, 0, 255), -1)
                                cv2.putText(display, f"P{idx}", (int(round(cx))+6, int(round(cy))+6),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

                            # compute delta vs prev_positions
                            if prev_positions is None:
                                prev_positions = current_positions
                                velocities = [(0.0, 0.0) for _ in current_positions]
                            else:
                                for idx in range(len(current_positions)):
                                    cx, cy = current_positions[idx]
                                    px, py = prev_positions[idx]
                                    dx = cx - px
                                    dy = cy - py
                                    # smoothing velocity
                                    vx_prev, vy_prev = velocities[idx]
                                    vx = vx_prev * SMOOTHING + dx * (1 - SMOOTHING)
                                    vy = vy_prev * SMOOTHING + dy * (1 - SMOOTHING)
                                    velocities[idx] = (vx, vy)
                                    dist = (dx*dx + dy*dy) ** 0.5

                                    if dist > movement_threshold:
                                        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                                        angle = float(np.degrees(np.arctan2(dy, dx))) if abs(dx) > 1e-6 or abs(dy) > 1e-6 else 0.0
                                        
                                        # Phan tich huong di chuyen
                                        mo_ta_ngang, mo_ta_doc, mo_ta_day_du = analyze_movement_direction(dx, dy, dist)
                                        
                                        # Print message voi huong di chuyen chi tiet
                                        print(f"[{now}] P{idx}: {mo_ta_day_du}")

                                    # update prev
                                    prev_positions[idx] = (cx, cy)

                    except Exception as e:
                        print("Lỗi khi gọi CoTracker trong bước tracking:", e)
                        traceback.print_exc()
                        # Do not crash; reset initialization to attempt re-init on next frames if necessary
                        is_tracking_initialized = False

        # UX overlay
        cv2.putText(display, f"Points: {len(selected_points)}  | Nguong: {movement_threshold}px",
                    (10, display.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)

        cv2.imshow("CoTracker - Click to select points", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("Thoát chương trình...")
            break
        elif key == ord(' '):
            if len(selected_points) > 0 and not is_tracking:
                roi_info = ""
                if roi_rect is not None:
                    rx, ry, rw, rh = roi_rect
                    roi_info = f" với ROI ({rw}x{rh}px)"
                    print(f"\nBắt đầu tracking {len(selected_points)} điểm{roi_info}...")
                else:
                    print(f"\nBắt đầu tracking {len(selected_points)} điểm (full frame)...")
                is_tracking = True
                is_tracking_initialized = False
                prev_positions = None
                velocities = None
                video_frames = []
                frame_count = 0
            elif is_tracking:
                print("Đang tracking! Nhấn 'r' để reset trước.")
            else:
                print("Chưa chọn điểm nào! Click chuột để chọn điểm.")
        elif key == ord('s'):  # S key - Select ROI
            if len(selected_points) > 0 and not is_tracking and not is_selecting_roi:
                print("\nChế độ chọn vùng ROI: Kéo chuột để vẽ hình chữ nhật quanh vùng cần tracking")
                is_selecting_roi = True
                roi_start_point = None
                roi_end_point = None
            elif is_tracking:
                print("Đang tracking! Nhấn 'r' để reset trước.")
            elif len(selected_points) == 0:
                print("Vui lòng chọn điểm tracking trước khi chọn vùng ROI!")
        elif key == ord('r'):
            selected_points = []
            is_tracking = False
            is_tracking_initialized = False
            prev_positions = None
            velocities = None
            video_frames = []
            frame_count = 0
            roi_rect = None
            roi_start_point = None
            roi_end_point = None
            is_selecting_roi = False
            is_drawing_roi = False
            print("Reset. Chọn lại điểm.")

finally:
    cap.release()
    cv2.destroyAllWindows()


    print("Kết thúc.")
