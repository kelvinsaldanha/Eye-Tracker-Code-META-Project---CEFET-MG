import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pyautogui
import math
import time
import os
from collections import deque

pyautogui.FAILSAFE = False
SCREEN_W, SCREEN_H = pyautogui.size()

# ✅ LANDMARK INDICES
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]
LEFT_EYEBROW = [300, 296, 334, 293]
RIGHT_EYEBROW = [107, 63, 105, 66]
NOSE_TIP = 1  # 🔑 STABLE ANCHOR

def euclidean_distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

def eye_aspect_ratio(eye_indices, landmarks, img_w, img_h):
    pts = [(lm.x * img_w, lm.y * img_h) for lm in landmarks]
    A = euclidean_distance(pts[eye_indices[1]], pts[eye_indices[5]])
    B = euclidean_distance(pts[eye_indices[2]], pts[eye_indices[4]])
    C = euclidean_distance(pts[eye_indices[0]], pts[eye_indices[3]])
    return (A + B) / (2.0 * C) if C > 0 else 0.0

def get_iris_center(iris_indices, landmarks):
    pts = [(lm.x, lm.y) for lm in landmarks]
    cx = sum(pts[i][0] for i in iris_indices) / len(iris_indices)
    cy = sum(pts[i][1] for i in iris_indices) / len(iris_indices)
    return cx, cy

def get_eyebrow_height(indices, landmarks, img_h):
    return sum(lm.y * img_h for lm in [landmarks[i] for i in indices]) / len(indices)

# ✅ Measure distance from Eyebrow to NOSE TIP
def get_brow_nose_distance_px(lm, img_h):
    brow_l_y = get_eyebrow_height(LEFT_EYEBROW, lm, img_h)
    brow_r_y = get_eyebrow_height(RIGHT_EYEBROW, lm, img_h)
    brow_avg_y = (brow_l_y + brow_r_y) / 2
    nose_y = lm[NOSE_TIP].y * img_h
    return nose_y - brow_avg_y

class EMA:
    def __init__(self, alpha=0.85):
        self.alpha = alpha
        self.x, self.y = None, None
    def update(self, new_x, new_y):
        if self.x is None:
            self.x, self.y = new_x, new_y
        self.x = self.alpha * self.x + (1 - self.alpha) * new_x
        self.y = self.alpha * self.y + (1 - self.alpha) * new_y
        return int(round(self.x)), int(round(self.y))

class EyeMouse:
    def __init__(self):
        print("⏳ Initializing MediaPipe Face Landmarker...")
        try:
            base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.3,
                min_face_presence_confidence=0.3,
                min_tracking_confidence=0.5
            )
            self.landmarker = vision.FaceLandmarker.create_from_options(options)
            print("✅ Model loaded!")
        except Exception as e:
            print(f"❌ Error: {e}"); exit()

        # Cursor & Gaze Mapping
        self.cursor_ema = EMA(alpha=0.85)
        self.calib_face_box = None
        self.is_calibrated = False
        
        # Blink Detection
        self.ear_threshold = 0.15
        
        # 🔒 INDEPENDENT 2-SECOND COOLDOWNS
        self.last_left_click_time = 0.0
        self.last_right_click_time = 0.0
        self.click_cooldown = 2.0
        
        # ⏱️ TIMING & STATE TRACKING
        self.l_hold_start = 0.0
        self.r_hold_start = 0.0
        self.l_was_closed = False
        self.r_was_closed = False
        self.drag_mode = False
        
        # ✅ EYEBROW DISTANCE-BASED DETECTION
        self.brow_nose_baseline = None      
        self.brow_raise_threshold_px = 15.0
        self.brow_raise_start = 0.0
        self.current_brow_nose_dist = 0.0   
        
        # Calibration & State Filtering
        self.last_both_closed = 0.0
        self.calib_msg_timer = 0.0
        self.prev_l_closed, self.prev_r_closed = False, False
        
        self.frame_count = 0
        self.fps_start = time.time()
        
        # 🖱️ SPACEBAR TOGGLE
        self.eye_control_active = True

    def calibrate(self, frame):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect(mp_img)
        
        if result.face_landmarks and result.face_landmarks[0]:
            lm = result.face_landmarks[0]
            xs = [int(l.x * w) for l in lm[:10]]
            ys = [int(l.y * h) for l in lm[:10]]
            self.calib_face_box = {
                'x': min(xs), 'y': min(ys),
                'w': max(xs) - min(xs), 'h': max(ys) - min(ys)
            }
            self.is_calibrated = True
            print(f"✅ Calibrated! Face box: {self.calib_face_box}")
            return True
        return False

    def map_gaze_to_screen(self, iris_x, iris_y, face_box, img_w, img_h):
        face_cx = face_box['x'] + face_box['w'] / 2
        face_cy = face_box['y'] + face_box['h'] / 2
        rel_x = (iris_x - face_cx) / face_box['w']
        rel_y = (iris_y - face_cy) / face_box['h']
        sensitivity = 1.8
        sx = SCREEN_W // 2 + rel_x * SCREEN_W * sensitivity
        sy = SCREEN_H // 2 + rel_y * SCREEN_H * sensitivity
        return int(max(0, min(SCREEN_W - 1, sx))), int(max(0, min(SCREEN_H - 1, sy)))

    def _reset_calib(self):
        self.cursor_ema = EMA(alpha=0.85)
        self.brow_nose_baseline = None
        if self.drag_mode:
            self.drag_mode = False
            pyautogui.mouseUp(button='right')
        self.l_hold_start = self.r_hold_start = 0.0
        self.l_was_closed = self.r_was_closed = False
        self.brow_raise_start = 0.0

    def _force_release_mouse(self):
        """Safety: release any held buttons to prevent stuck clicks"""
        if self.drag_mode:
            self.drag_mode = False
            pyautogui.mouseUp(button='right')
        self.l_hold_start = 0.0
        self.r_hold_start = 0.0
        self.l_was_closed = False
        self.r_was_closed = False

    def process(self, frame):
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect(mp_img)
        
        now = time.time()
        status_txt = "NO FACE"
        status_col = (0, 0, 255)
        l_ear, r_ear = 0.0, 0.0
        lm = None
        brow_hold_time = 0
        
        # 🖱️ IF PHYSICAL MODE: Skip all eye logic, keep UI alive
        if not self.eye_control_active:
            self._force_release_mouse()
            status_txt = "🖱️ PHYSICAL MOUSE MODE (Spacebar to toggle)"
            status_col = (100, 100, 100)
            self._draw_ui(frame, l_ear, r_ear, None, status_txt, status_col, 0)
            return frame

        if result.face_landmarks and len(result.face_landmarks) > 0:
            lm = result.face_landmarks[0]
            l_ear = eye_aspect_ratio(LEFT_EYE, lm, w, h)
            r_ear = eye_aspect_ratio(RIGHT_EYE, lm, w, h)
            
            l_closed = l_ear < self.ear_threshold
            r_closed = r_ear < self.ear_threshold
            
            was_idle = not self.prev_l_closed and not self.prev_r_closed
            self.prev_l_closed, self.prev_r_closed = l_closed, r_closed
            
            if l_closed and not self.l_was_closed:
                self.l_hold_start = now
                self.l_was_closed = True
            if r_closed and not self.r_was_closed:
                self.r_hold_start = now
                self.r_was_closed = True

            # ==========================================
            # 🔵 CALIBRATION: Both eyes closed FROM IDLE only
            # ==========================================
            if l_closed and r_closed and was_idle and (now - self.last_both_closed > 1.5):
                self.last_both_closed = now
                self._reset_calib()
                status_txt = "🔄 CALIBRATED & RESET (From Idle)"
                status_col = (0, 255, 255)
                self.calib_msg_timer = 2.0

            # ==========================================
            # 🟢 DRAG MODE: Right eye held >0.5s
            # ==========================================
            elif self.drag_mode:
                if r_closed:
                    status_txt = "🎯 DRAGGING..."
                else:
                    self.drag_mode = False
                    pyautogui.mouseUp(button='right')
                    status_txt = "🎯 DRAG RELEASED"

            elif r_closed and not l_closed and self.r_was_closed:
                r_dur = now - self.r_hold_start
                if r_dur >= 0.5 and not self.drag_mode:
                    self.drag_mode = True
                    pyautogui.mouseDown(button='right')
                    status_txt = "🎯 DRAG MODE (Move Left Eye)"
                    status_col = (0, 255, 0)
                elif not self.drag_mode:
                    status_txt = f"👁️ RIGHT HOLD: {r_dur:.2f}s (<0.5s=Left Click)"
                    status_col = (0, 165, 255)

            # ==========================================
            # 🔴 LEFT EYE RELEASE -> RIGHT CLICK (<0.5s)
            # ==========================================
            elif not l_closed and self.l_was_closed:
                l_dur = now - self.l_hold_start
                if l_dur < 0.5 and not self.drag_mode:
                    if now - self.last_right_click_time > self.click_cooldown:
                        pyautogui.click(button='right')
                        self.last_right_click_time = now
                        status_txt = "🖱️ RIGHT CLICK (Left Eye <0.5s)"
                        status_col = (255, 0, 255)
                self.l_was_closed = False
                self.l_hold_start = 0.0

            # ==========================================
            # 🟠 RIGHT EYE RELEASE -> LEFT CLICK (<0.5s) or End Drag
            # ==========================================
            elif not r_closed and self.r_was_closed:
                r_dur = now - self.r_hold_start
                if r_dur < 0.5 and not self.drag_mode:
                    if now - self.last_left_click_time > self.click_cooldown:
                        pyautogui.click(button='left')
                        self.last_left_click_time = now
                        status_txt = "🖱️ LEFT CLICK (Right Eye <0.5s)"
                        status_col = (0, 0, 255)
                self.r_was_closed = False
                self.r_hold_start = 0.0

            # ==========================================
            # 🟣 EYEBROW RAISE -> DOUBLE CLICK (1.0s hold)
            # ==========================================
            self.current_brow_nose_dist = get_brow_nose_distance_px(lm, h)
            
            if self.brow_nose_baseline is None:
                self.brow_nose_baseline = self.current_brow_nose_dist
            else:
                deviation = self.current_brow_nose_dist - self.brow_nose_baseline
                if deviation < 8:
                    self.brow_nose_baseline = 0.96 * self.brow_nose_baseline + 0.04 * self.current_brow_nose_dist

            brow_raised = (self.current_brow_nose_dist - self.brow_nose_baseline) > self.brow_raise_threshold_px
            
            if brow_raised:
                if self.brow_raise_start == 0:
                    self.brow_raise_start = now
                brow_hold_time = now - self.brow_raise_start
                if brow_hold_time >= 1.0 and not self.drag_mode:
                    if now - self.last_left_click_time > self.click_cooldown:
                        pyautogui.click(button='left')
                        time.sleep(0.05)
                        pyautogui.click(button='left')
                        self.last_left_click_time = now
                        self.brow_raise_start = 0
                        status_txt = "🖱️ DOUBLE CLICK (Brow Raise)"
                        status_col = (255, 0, 255)
            else:
                self.brow_raise_start = 0
                brow_hold_time = 0

            if self.calib_msg_timer > 0:
                self.calib_msg_timer -= 1/30.0
                status_txt = "🔄 CALIBRATED & RESET (From Idle)"
                status_col = (0, 255, 255)

            # ==========================================
            # 🖱️ CURSOR MOVEMENT
            # ==========================================
            if self.is_calibrated and self.calib_face_box:
                if self.drag_mode:
                    ix, iy = get_iris_center(LEFT_IRIS, lm)
                else:
                    lx, ly = get_iris_center(LEFT_IRIS, lm)
                    rx, ry = get_iris_center(RIGHT_IRIS, lm)
                    ix, iy = (lx+rx)/2, (ly+ry)/2
                
                iris_px = (ix * w, iy * h)
                tx, ty = self.map_gaze_to_screen(iris_px[0], iris_px[1], self.calib_face_box, w, h)
                sx, sy = self.cursor_ema.update(tx, ty)
                
                if not (self.drag_mode and r_closed):
                    pyautogui.moveTo(sx, sy, duration=0.01)
                
                cv2.circle(frame, (int(iris_px[0]), int(iris_px[1])), 8, (0, 255, 0), 2)
                cv2.circle(frame, (int(iris_px[0]), int(iris_px[1])), 3, (0, 255, 0), -1)

            if lm is not None:
                for idx in LEFT_EYE + RIGHT_EYE:
                    cv2.circle(frame, (int(lm[idx].x*w), int(lm[idx].y*h)), 1, (255, 0, 0), -1)
                for idx in LEFT_EYEBROW + RIGHT_EYEBROW:
                    cv2.circle(frame, (int(lm[idx].x*w), int(lm[idx].y*h)), 1, (0, 165, 255), -1)
                cv2.circle(frame, (int(lm[NOSE_TIP].x*w), int(lm[NOSE_TIP].y*h)), 4, (0, 255, 255), -1)

        self._draw_ui(frame, l_ear, r_ear, lm, status_txt, status_col, brow_hold_time)
        return frame

    def _draw_ui(self, frame, l_ear, r_ear, lm, status_txt, status_col, brow_hold_time):
        h, w = frame.shape[:2]
        
        cv2.rectangle(frame, (0, 0), (w, 60), (0, 0, 0), -1)
        cv2.putText(frame, status_txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, status_col, 2)

        l_col = (0, 0, 255) if (l_ear < self.ear_threshold) else (0, 255, 0)
        r_col = (0, 0, 255) if (r_ear < self.ear_threshold) else (0, 255, 0)
        cv2.circle(frame, (w-60, 30), 15, l_col, -1)
        cv2.circle(frame, (w-120, 30), 15, r_col, -1)
        cv2.putText(frame, "L", (w-68, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv2.putText(frame, "R", (w-128, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        bar_w = 300
        bx_g = w//2 - bar_w//2
        
        r_hold_pct = 0
        if self.r_was_closed and not self.drag_mode:
            r_hold_pct = min(1.0, (time.time() - self.r_hold_start) / 0.5)
        elif self.drag_mode:
            r_hold_pct = 1.0
            
        by_g = h - 80
        cv2.rectangle(frame, (bx_g, by_g), (bx_g+bar_w, by_g+12), (50,50,50), -1)
        cv2.rectangle(frame, (bx_g, by_g), (bx_g+int(bar_w*r_hold_pct), by_g+12), (0, 165, 255), -1)
        cv2.putText(frame, "RIGHT HOLD (Drag at 0.5s)", (bx_g, by_g-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)

        # Zero-Based Brow Deviation Bar
        baseline = self.brow_nose_baseline if self.brow_nose_baseline is not None else 0
        deviation = self.current_brow_nose_dist - baseline
        if deviation < 0: deviation = 0
        
        max_dev = 50.0
        fill_pct = min(1.0, deviation / max_dev)
        by_brow = h - 40
        cv2.rectangle(frame, (bx_g, by_brow), (bx_g+bar_w, by_brow+12), (50,50,50), -1)
        cv2.rectangle(frame, (bx_g, by_brow), (bx_g+int(bar_w*fill_pct), by_brow+12), (180, 0, 255), -1)
        
        thresh_pct = min(1.0, self.brow_raise_threshold_px / max_dev)
        thresh_x = bx_g + int(bar_w * thresh_pct)
        cv2.line(frame, (thresh_x, by_brow-4), (thresh_x, by_brow+16), (255, 255, 0), 2)
        
        cv2.putText(frame, f"BROW DEV: {deviation:.1f}px | THRESH: {self.brow_raise_threshold_px}px [[]/]]", 
                   (bx_g, by_brow-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        t_pos = int(((self.ear_threshold - 0.05) / 0.35) * bar_w)
        t_pos = max(0, min(bar_w, t_pos))
        by_thresh = h - 115
        cv2.rectangle(frame, (bx_g, by_thresh), (bx_g+bar_w, by_thresh+12), (50,50,50), -1)
        cv2.rectangle(frame, (bx_g+t_pos, by_thresh-2), (bx_g+t_pos+4, by_thresh+14), (255, 255, 0), -1)
        cv2.putText(frame, f"BLINK THRESH: {self.ear_threshold:.3f}  [+/-] Adjust", (bx_g, by_thresh-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        l_cd = max(0, self.click_cooldown - (time.time() - self.last_left_click_time))
        r_cd = max(0, self.click_cooldown - (time.time() - self.last_right_click_time))
        cv2.putText(frame, f"L-CD: {l_cd:.1f}s  |  R-CD: {r_cd:.1f}s", (10, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)

        self.frame_count += 1
        if self.frame_count % 30 == 0:
            fps = 30 / (time.time() - self.fps_start)
            self.fps_start = time.time()
            cv2.putText(frame, f"FPS: {fps:.1f}", (w-100, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

def download_face_model():
    url = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'
    if not os.path.exists('face_landmarker.task'):
        print("⏳ Downloading face model (~80MB)...")
        import urllib.request
        urllib.request.urlretrieve(url, 'face_landmarker.task')
        print("✅ Model downloaded!")

def main():
    download_face_model()
    print("\n👁️ EYE MOUSE - SPACEBAR TOGGLE + FIXED UI")
    print("🔵 Close Both Eyes (from idle) -> CALIBRATE/RESET")
    print("🔴 Close RIGHT Eye <0.5s -> LEFT CLICK (2s cooldown)")
    print("🟠 Close LEFT Eye <0.5s -> RIGHT CLICK (2s cooldown)")
    print("🟢 Hold RIGHT Eye >0.5s -> DRAG MODE (Move LEFT Eye)")
    print("🟣 Raise Brows >1.0s -> DOUBLE CLICK (Deviation based)")
    print("⌨️ [+] / [-] -> Adjust Blink Threshold")
    print("⌨️ [[] / ]]    -> Adjust Brow Raise Threshold")
    print("⌨️ [Spacebar]  -> TOGGLE EYE / PHYSICAL MOUSE")
    print("⌨️ [C]         -> Manual Recalibrate")
    print("="*70)
    
    em = EyeMouse()
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened(): 
        print("❌ Camera fail"); 
        return
        
    calibrated = False
    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)
        
        if not calibrated and not em.is_calibrated:
            em.calibrate(frame)
            calibrated = True
            
        out = em.process(frame)
        
        if not em.is_calibrated:
            cv2.putText(out, "🎯 Position face to calibrate...", (200, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            
        # Show current mode overlay
        mode_txt = "👁️ EYE CONTROL MODE" if em.eye_control_active else "🖱️ PHYSICAL MOUSE MODE"
        mode_col = (0, 255, 0) if em.eye_control_active else (100, 100, 255)
        cv2.putText(out, mode_txt, (out.shape[1]//2 - 180, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, mode_col, 2)
            
        cv2.imshow('👁️ Eye Mouse Control', out)
        
        k = cv2.waitKey(1) & 0xFF
        if k in [ord('q'), 27]: break
        elif k == 32:  # 🔑 SPACEBAR TOGGLE
            em.eye_control_active = not em.eye_control_active
            if em.eye_control_active:
                print("👁️ Switched to EYE CONTROL MODE")
            else:
                print("🖱️ Switched to PHYSICAL MOUSE MODE")
        elif k == ord('+') or k == ord('='):
            em.ear_threshold = min(0.40, em.ear_threshold + 0.01)
            print(f"🔼 Blink Threshold: {em.ear_threshold:.3f}")
        elif k == ord('-') or k == ord('_'):
            em.ear_threshold = max(0.05, em.ear_threshold - 0.01)
            print(f"🔽 Blink Threshold: {em.ear_threshold:.3f}")
        elif k == ord('['):
            em.brow_raise_threshold_px = max(5, em.brow_raise_threshold_px - 1)
            print(f"🔽 Brow Raise Threshold: {em.brow_raise_threshold_px:.1f}px")
        elif k == ord(']'):
            em.brow_raise_threshold_px = min(50, em.brow_raise_threshold_px + 1)
            print(f"🔼 Brow Raise Threshold: {em.brow_raise_threshold_px:.1f}px")
        elif k == ord('c'):
            em.is_calibrated = False
            em.calibrate(frame)
            print("🔄 Manual Recalibrate")
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
