# detector.py
"""
Small-cabin tuned detector:
- motion detection + optical flow
- hybrid face detection: downscale fast-pass + crop-on-motion full-res pass
- face recognition (face_recognition)
- harassment detection (unknown near known)
- centroid-based fall detection
- publishes events via integration.publish_event (image saving + SMS/logging)
"""

import os
import time
from datetime import datetime
from collections import deque
import cv2
import face_recognition
import numpy as np

import config
from integration import publish_event

# ------------------ SMALL-CABIN TUNABLES ------------------
# Put these into config.py if you prefer centralized config.
FACES_DIR = config.FACES_DIR if hasattr(config, "FACES_DIR") else "./faces"
VIDEO_SOURCE = 0
FRAME_WIDTH = 800            # larger so faces are clearer in-cabin
RESIZE_FOR_RECOG = 0.5      # less downscale => better detection on small faces
MIN_CONTOUR_AREA = 800
MOTION_AREA_THRESHOLD = 0.02
FLOW_MAG_THRESHOLD = 1.4
FLOW_AREA_THRESHOLD = 0.01
SUSTAINED_FIGHT_SECONDS = 2
SUSTAINED_HARASS_SECONDS = 4
CLOSE_PROXIMITY_FRAC = 0.18
SNAPSHOT_DIR = config.EVENTS_DIR if hasattr(config, "EVENTS_DIR") else "./events"
SNAPSHOT_COOLDOWN = config.DEBOUNCE_COOLDOWN if hasattr(config, "DEBOUNCE_COOLDOWN") else 3
FORCE_FACE_EVERY_N_FRAMES = 3
TOLERANCE = 0.55
# ---------------------------------------------------------

# ---------- FALL DETECTION params ----------
tracks = {}
next_track_id = 0
FALL_DROP_FRAC = 0.18
FALL_OBS_WINDOW = 1.0
FALL_LOW_FRAC = 0.65
FALL_TRACK_STALE = 2.0
FALL_COOLDOWN = 8.0
MAX_TRACK_HISTORY = 15
DIST_MATCH_THRESH = 60
# --------------------------------------------

# ---------- Load known faces ----------
known_face_encodings = []
known_face_names = []
for folder in ["students", "teachers"]:
    path = os.path.join(FACES_DIR, folder)
    if not os.path.exists(path):
        continue
    for filename in os.listdir(path):
        if filename.lower().endswith(('.jpg', '.png', '.jpeg')):
            img_path = os.path.join(path, filename)
            try:
                image = face_recognition.load_image_file(img_path)
                encs = face_recognition.face_encodings(image)
                if len(encs) > 0:
                    known_face_encodings.append(encs[0])
                    known_face_names.append(os.path.splitext(filename)[0])
                else:
                    print(f"⚠️ No face found in {filename}")
            except Exception as e:
                print(f"⚠️ Error loading {filename}: {e}")

print("=== Known faces ===")
for n in known_face_names:
    print(" -", n)
print(f"✅ Loaded {len(known_face_names)} known faces")

# ---------- Video setup ----------
cap = cv2.VideoCapture(VIDEO_SOURCE)
if not cap.isOpened():
    raise RuntimeError("Cannot open video source")

# optional: try to set capture resolution (depends on camera)
try:
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
except Exception:
    pass

back_sub = cv2.createBackgroundSubtractorMOG2(history=700, varThreshold=40, detectShadows=True)
prev_gray = None

# bookkeeping
fight_start = None
harass_timers = {}
last_snapshot_time = 0
frame_idx = 0

def resize_keep_aspect(frame, width):
    h, w = frame.shape[:2]
    if w == width:
        return frame
    r = width / float(w)
    return cv2.resize(frame, (width, int(h * r)), interpolation=cv2.INTER_LINEAR)

def face_centroid(box):
    l,t,r,b = box
    return int((l+r)/2), int((t+b)/2)

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = resize_keep_aspect(frame, FRAME_WIDTH)
        h, w = frame.shape[:2]
        frame_area = h * w
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ---------- MOTION MASK ----------
        fg = back_sub.apply(frame)
        _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel, iterations=1)
        fg = cv2.morphologyEx(fg, cv2.MORPH_DILATE, kernel, iterations=2)

        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        motion_boxes = []
        total_motion_area = 0
        motion_mask = np.zeros((h,w), dtype=np.uint8)

        for c in contours:
            a = cv2.contourArea(c)
            if a < MIN_CONTOUR_AREA:
                continue
            x,y,ww,hh = cv2.boundingRect(c)
            motion_boxes.append((x,y,ww,hh))
            total_motion_area += a
            cv2.rectangle(motion_mask, (x,y), (x+ww, y+hh), 255, -1)

        motion_score = total_motion_area / float(frame_area) if frame_area>0 else 0
        motion_present = len(motion_boxes) > 0

        # ---------- OPTICAL FLOW inside motion_mask ----------
        flow_energy_frac = 0.0
        avg_flow_mag = 0.0
        if prev_gray is not None and motion_present:
            flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None,
                                                pyr_scale=0.5, levels=3, winsize=15,
                                                iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
            mag, ang = cv2.cartToPolar(flow[...,0], flow[...,1])
            motion_pixels = motion_mask > 0
            if np.count_nonzero(motion_pixels) > 0:
                mags_in_motion = mag[motion_pixels]
                avg_flow_mag = float(np.mean(mags_in_motion))
                high_mags = mags_in_motion > FLOW_MAG_THRESHOLD
                flow_energy_frac = float(np.count_nonzero(high_mags)) / float(frame_area)
            else:
                avg_flow_mag = 0.0
                flow_energy_frac = 0.0

        # ---------- HYBRID FACE DETECTION + RECOGNITION ----------
        faces = []
        face_names = []
        perform_face = (motion_present or (frame_idx % FORCE_FACE_EVERY_N_FRAMES == 0))
        if perform_face:
            # fast downscaled pass
            small = cv2.resize(frame, (0,0), fx=RESIZE_FOR_RECOG, fy=RESIZE_FOR_RECOG)
            rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            try:
                locations = face_recognition.face_locations(rgb_small)
                encs = face_recognition.face_encodings(rgb_small, locations)
            except Exception:
                locations = []
                encs = []
            # scale results up
            for (top, right, bottom, left), enc in zip(locations, encs):
                name = "Unknown"
                if len(known_face_encodings) > 0:
                    dists = face_recognition.face_distance(known_face_encodings, enc)
                    best_idx = np.argmin(dists)
                    matches = face_recognition.compare_faces(known_face_encodings, enc, tolerance=TOLERANCE)
                    if matches[best_idx]:
                        name = known_face_names[best_idx]
                top = int(top / RESIZE_FOR_RECOG)
                right = int(right / RESIZE_FOR_RECOG)
                bottom = int(bottom / RESIZE_FOR_RECOG)
                left = int(left / RESIZE_FOR_RECOG)
                faces.append((left, top, right, bottom))
                face_names.append(name)

            # motion-based high-res crop pass (detect small faces)
            if motion_present and len(motion_boxes) > 0:
                for (mx, my, mww, mhh) in motion_boxes:
                    pad = int(max(mww, mhh) * 0.5)
                    x1 = max(0, mx - pad)
                    y1 = max(0, my - pad)
                    x2 = min(w, mx + mww + pad)
                    y2 = min(h, my + mhh + pad)
                    crop = frame[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue
                    rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    try:
                        locs = face_recognition.face_locations(rgb_crop)
                        encs_crop = face_recognition.face_encodings(rgb_crop, locs)
                    except Exception:
                        locs = []
                        encs_crop = []
                    if len(locs) == 0:
                        continue
                    for (top, right, bottom, left), enc in zip(locs, encs_crop):
                        ft = y1 + top
                        fr = x1 + right
                        fb = y1 + bottom
                        fl = x1 + left
                        # skip if overlapping an existing face
                        overlap = False
                        for (ol, ot, orr, ob) in faces:
                            dx = max(0, min(fr, orr) - max(fl, ol))
                            dy = max(0, min(fb, ob) - max(ft, ot))
                            if dx * dy > 0:
                                overlap = True
                                break
                        if overlap:
                            continue
                        name = "Unknown"
                        if len(known_face_encodings) > 0:
                            dists = face_recognition.face_distance(known_face_encodings, enc)
                            best_idx = np.argmin(dists)
                            matches = face_recognition.compare_faces(known_face_encodings, enc, tolerance=TOLERANCE)
                            if matches[best_idx]:
                                name = known_face_names[best_idx]
                        faces.append((int(fl), int(ft), int(fr), int(fb)))
                        face_names.append(name)

        # ---------- HARASSMENT CHECK ----------
        now = time.time()
        harassment_alerts = []
        centroids = [face_centroid(b) for b in faces]
        known_indices = [i for i,n in enumerate(face_names) if n != "Unknown"]
        unknown_indices = [i for i,n in enumerate(face_names) if n == "Unknown"]

        for ui in unknown_indices:
            ux,uy = centroids[ui]
            closest_known = None
            closest_dist = float("inf")
            for ki in known_indices:
                kx,ky = centroids[ki]
                dist = np.hypot(kx-ux, ky-uy)
                if dist < closest_dist:
                    closest_dist = dist
                    closest_known = ki
            if closest_known is not None:
                dist_frac = closest_dist / float(w)
                key = f"unk_{ui}_to_known_{closest_known}"
                if dist_frac <= CLOSE_PROXIMITY_FRAC:
                    if key not in harass_timers:
                        harass_timers[key] = now
                    elapsed = now - harass_timers[key]
                    if elapsed >= SUSTAINED_HARASS_SECONDS:
                        harassment_alerts.append((ui, closest_known, elapsed, dist_frac))
                else:
                    if key in harass_timers:
                        del harass_timers[key]

        # prune timers
        valid_keys = set()
        for ui in unknown_indices:
            for ki in known_indices:
                valid_keys.add(f"unk_{ui}_to_known_{ki}")
        for k in list(harass_timers.keys()):
            if k not in valid_keys:
                del harass_timers[k]

        # ---------- FALL DETECTION ----------
        nowt = now
        cur_points = []
        for (x,y) in centroids:
            cur_points.append((x,y))

        # remove stale tracks
        for tid in list(tracks.keys()):
            if tracks[tid].get("last_seen", 0) < nowt - FALL_TRACK_STALE:
                del tracks[tid]

        # last positions
        last_positions = {}
        for tid, tr in tracks.items():
            if tr["centroids"]:
                lx, ly, lt = tr["centroids"][-1]
                last_positions[tid] = (lx, ly)

        # assign centroids to tracks greedily
        assignments = {}
        used_tids = set()
        for i, (cx, cy) in enumerate(cur_points):
            best_tid = None
            best_d = None
            for tid, (lx, ly) in last_positions.items():
                if tid in used_tids:
                    continue
                d = ((cx - lx)**2 + (cy - ly)**2)**0.5
                if best_d is None or d < best_d:
                    best_d = d
                    best_tid = tid
            if best_d is not None and best_d <= DIST_MATCH_THRESH:
                assignments[i] = best_tid
                used_tids.add(best_tid)
            else:
                assignments[i] = None

        # update/create tracks
        for i, (cx, cy) in enumerate(cur_points):
            name = face_names[i] if i < len(face_names) else "Unknown"
            tid = assignments.get(i)
            if tid is None:
                tid = next_track_id
                next_track_id += 1
                tracks[tid] = {
                    "centroids": deque(maxlen=MAX_TRACK_HISTORY),
                    "last_seen": nowt,
                    "name": name,
                    "fell_at": None
                }
            tracks[tid]["centroids"].append((cx, cy, nowt))
            tracks[tid]["last_seen"] = nowt
            tracks[tid]["name"] = name

        # evaluate fall condition per track
        for tid, tr in list(tracks.items()):
            pts = list(tr["centroids"])
            if len(pts) < 2:
                continue
            earliest = None
            for (px, py, pt) in pts:
                if pt <= nowt - FALL_OBS_WINDOW:
                    earliest = (px, py, pt)
                    break
            if earliest is None:
                earliest = pts[0]
            ex, ey, et = earliest
            lx, ly, lt = pts[-1]
            dy = ly - ey
            drop_frac = dy / float(h) if h>0 else 0.0
            cur_y_frac = ly / float(h) if h>0 else 0.0
            last_fell = tr.get("fell_at")
            if drop_frac >= FALL_DROP_FRAC and cur_y_frac >= FALL_LOW_FRAC:
                if not last_fell or (nowt - last_fell) > FALL_COOLDOWN:
                    tr["fell_at"] = nowt
                    person_for_sms = tr.get("name", "Unknown")
                    tmp_fname = os.path.join(SNAPSHOT_DIR, f"fall_{int(nowt)}.jpg")
                    cv2.imwrite(tmp_fname, frame)
                    print(f"[FALL] Track {tid} ({person_for_sms}) fall detected: drop={drop_frac:.3f} yfrac={cur_y_frac:.3f} -> {tmp_fname}")
                    try:
                        publish_event("FALL", tmp_fname, person_for_sms)
                    except Exception as e:
                        print("[detector] publish_event (FALL) failed:", e)

        # ---------- FIGHT CHECK ----------
        fight_signal = False
        fight_reason = ""
        person_count = len(faces)
        high_flow = flow_energy_frac > FLOW_AREA_THRESHOLD and avg_flow_mag > FLOW_MAG_THRESHOLD
        large_motion = motion_score > MOTION_AREA_THRESHOLD

        if (person_count >= 2) and (high_flow or large_motion):
            if fight_start is None:
                fight_start = now
            else:
                if now - fight_start >= SUSTAINED_FIGHT_SECONDS:
                    fight_signal = True
                    fight_reason = f"People:{person_count} FlowEnergy:{flow_energy_frac:.4f} AvgMag:{avg_flow_mag:.2f} MotionScore:{motion_score:.3f}"
        else:
            fight_start = None

        # ---------- DRAW OVERLAYS ----------
        for (x,y,ww,hh) in motion_boxes:
            cv2.rectangle(frame, (x,y), (x+ww, y+hh), (0,255,0), 2)

        for (box, name) in zip(faces, face_names):
            l,t,r,b = box
            color = (255,0,0) if name != "Unknown" else (0,0,255)
            cv2.rectangle(frame, (l,t), (r,b), color, 2)
            cv2.rectangle(frame, (l, b-25), (r, b), color, cv2.FILLED)
            cv2.putText(frame, name, (l+6, b-6), cv2.FONT_HERSHEY_DUPLEX, 0.6, (255,255,255), 1)

        cv2.putText(frame, f"People:{person_count} MotionScore:{motion_score:.3f}", (10,20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
        cv2.putText(frame, f"FlowAvg:{avg_flow_mag:.2f} FlowEnergy:{flow_energy_frac:.4f}", (10,44), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

        yline = 68
        if harassment_alerts:
            for (ui, ki, elapsed, dist_frac) in harassment_alerts:
                unk_name = f"Unknown#{ui}"
                known_name = face_names[ki]
                text = f"HARASS: {unk_name} near {known_name} ({elapsed:.1f}s)"
                cv2.putText(frame, text, (10, yline), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
                yline += 22

        # show recent fall overlays
        for tid, tr in list(tracks.items()):
            if tr.get("fell_at") and (time.time() - tr["fell_at"]) < 6.0:
                who = tr.get("name", "Unknown")
                txt = f"FALL: {who}"
                cv2.putText(frame, txt, (10, yline), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
                yline += 26

        if fight_signal:
            cv2.putText(frame, "FIGHT DETECTED", (10, yline), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 3)
            yline += 34

        cv2.imshow("Fight + Harassment Detector", frame)

        # ---------- ACTIONS on alerts ----------
        triggered = False
        alert_text = ""
        if harassment_alerts:
            triggered = True
            alert_text = f"HarassmentAlerts:{len(harassment_alerts)}"
        if fight_signal:
            triggered = True
            alert_text = "FIGHT"

        if triggered and (now - last_snapshot_time > SNAPSHOT_COOLDOWN):
            fname = os.path.join(SNAPSHOT_DIR, f"alert_{int(now)}.jpg")
            cv2.imwrite(fname, frame)
            print(f"[ALERT] {alert_text} at {datetime.now().strftime('%H:%M:%S')} -> saved {fname}")
            last_snapshot_time = now
            try:
                person_for_sms = "Unknown"
                if harassment_alerts:
                    ui,ki,_,_ = harassment_alerts[0]
                    person_for_sms = face_names[ki] if face_names[ki] != "Unknown" else f"Unknown#{ui}"
                elif person_count>0:
                    person_for_sms = face_names[0]
                publish_event(alert_text, fname, person_for_sms)
            except Exception as e:
                print("[detector] publish_event failed:", e)

        # ---------- housekeeping ----------
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('s'):
            fname = os.path.join(SNAPSHOT_DIR, f"manual_{int(now)}.jpg")
            cv2.imwrite(fname, frame)
            print(f"[i] Manual snapshot saved: {fname}")

        prev_gray = gray.copy()
        frame_idx += 1

finally:
    cap.release()
    cv2.destroyAllWindows()
