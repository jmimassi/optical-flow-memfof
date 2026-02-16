#!/usr/bin/env python3
"""
2-panel optical flow comparison with persistent tracking + trails:
  1. XFeat init → MEMFOF tracking (pure flow)
  2. XFeat init → MEMFOF initial + LK refined + RANSAC
Both panels: colored trails, unique color per point, outlier counter.
"""

import cv2
import numpy as np
import torch
import time

# ── Config ──────────────────────────────────────────────────────────────────
VIDEO_PATH = "Video №2.mp4"
MASK_PATH = "overlay_mask.png"
OUTPUT_PATH = "flow_comparison.mp4"
MAX_SECONDS = 30
PROCESS_H, PROCESS_W = 448, 800
PANEL_W, PANEL_H = 960, 540
XFEAT_TOP_K = 512
MEMFOF_ITERS = 4
LK_WIN_SIZE = (21, 21)
LK_MAX_LEVEL = 3
RANSAC_REPROJ_THRESH = 3.0
TRAIL_LENGTH = 15          # how many past positions to draw
REINJECT_EVERY = 30        # re-inject fresh XFeat points every N frames
MIN_POINTS = 50            # re-inject if below this

# ── Load mask ───────────────────────────────────────────────────────────────
mask_orig = cv2.imread(MASK_PATH, cv2.IMREAD_GRAYSCALE)
mask_process = cv2.resize(mask_orig, (PROCESS_W, PROCESS_H))
track_mask = (mask_process < 128).astype(np.uint8) * 255
print(f"Mask: trackable area {np.mean(track_mask > 0)*100:.1f}%")

# ── Load models ─────────────────────────────────────────────────────────────
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

print("Loading MEMFOF...")
from memfof import MEMFOF
model = MEMFOF.from_pretrained("egorchistov/optical-flow-MEMFOF-Tartan-T-TSKH").eval().to(device)

print("Loading XFeat...")
xfeat = torch.hub.load("verlab/accelerated_features", "XFeat", pretrained=True, top_k=XFEAT_TOP_K)
xfeat = xfeat.eval()

# ── Video I/O ───────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
max_frames = int(MAX_SECONDS * fps)
start_frame = (total_frames - max_frames) // 2
cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
print(f"Video: {int(cap.get(3))}x{int(cap.get(4))} @ {fps}fps")
print(f"Starting at frame {start_frame} ({start_frame/fps:.1f}s), processing {max_frames} frames")

out_w = PANEL_W * 2
out_h = PANEL_H + 40
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (out_w, out_h))

# ── Helpers ─────────────────────────────────────────────────────────────────
def frame_to_tensor(frame_bgr):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float()

def filter_by_mask(pts):
    if len(pts) == 0:
        return np.array([], dtype=bool)
    xi = np.clip(pts[:, 0].astype(int), 0, PROCESS_W - 1)
    yi = np.clip(pts[:, 1].astype(int), 0, PROCESS_H - 1)
    return track_mask[yi, xi] > 0

def random_colors(n):
    """Generate N distinct bright colors in BGR."""
    colors = np.zeros((n, 3), dtype=np.uint8)
    for i in range(n):
        hue = int((i * 137.508) % 180)  # golden angle spread
        hsv = np.array([[[hue, 220, 230]]], dtype=np.uint8)
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        colors[i] = bgr[0, 0]
    return colors

def detect_xfeat(frame):
    """Detect XFeat keypoints, filter by mask, return (pts, colors)."""
    with torch.inference_mode():
        inp = frame_to_tensor(frame).to(device) / 255.0
        out = xfeat.detectAndCompute(inp, top_k=XFEAT_TOP_K)[0]
        pts = out["keypoints"].cpu().numpy()
    mask_ok = filter_by_mask(pts)
    pts = pts[mask_ok]
    colors = random_colors(len(pts))
    return pts.astype(np.float32), colors

def draw_trails(img, trails, colors, scale_x, scale_y):
    """Draw colored trails on image. trails: list of (N_history, 2) arrays."""
    vis = img.copy()
    for i, trail in enumerate(trails):
        if len(trail) < 2:
            continue
        c = tuple(int(v) for v in colors[i])
        for j in range(1, len(trail)):
            alpha = j / len(trail)  # fade: older = dimmer
            thickness = max(1, int(alpha * 2))
            x0 = int(trail[j-1][0] * scale_x)
            y0 = int(trail[j-1][1] * scale_y)
            x1 = int(trail[j][0] * scale_x)
            y1 = int(trail[j][1] * scale_y)
            cv2.line(vis, (x0, y0), (x1, y1), c, thickness, cv2.LINE_AA)
        # Current position dot
        cx = int(trail[-1][0] * scale_x)
        cy = int(trail[-1][1] * scale_y)
        cv2.circle(vis, (cx, cy), 3, c, -1, cv2.LINE_AA)
    return vis

def add_label(panel, text, extra=""):
    label_bar = np.zeros((40, panel.shape[1], 3), dtype=np.uint8)
    cv2.putText(label_bar, text, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    if extra:
        cv2.putText(label_bar, extra, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
    return np.vstack([label_bar, panel])

# ── Tracking state ──────────────────────────────────────────────────────────
# Panel 1: pure MEMFOF tracking
p1_pts = None       # (N, 2) current positions
p1_colors = None    # (N, 3) BGR colors
p1_trails = None    # list of lists of (x,y) history

# Panel 2: MEMFOF + LK + RANSAC
p2_pts = None
p2_colors = None
p2_trails = None

frames_buffer = []
fmap_cache = [None, None, None]
prev_gray = None
frame_idx = 0
t_start = time.time()
p1_total_outliers = 0
p2_total_outliers = 0

print("Processing...")

while frame_idx < max_frames:
    ret, frame_orig = cap.read()
    if not ret:
        break

    frame_resized = cv2.resize(frame_orig, (PROCESS_W, PROCESS_H))
    frames_buffer.append(frame_resized)

    if len(frames_buffer) < 3:
        frame_idx += 1
        continue

    mid_frame = frames_buffer[1]
    mid_gray = cv2.cvtColor(mid_frame, cv2.COLOR_BGR2GRAY)
    panel_bg = cv2.resize(mid_frame, (PANEL_W, PANEL_H))
    scale_x = PANEL_W / PROCESS_W
    scale_y = PANEL_H / PROCESS_H

    # ── MEMFOF ───────────────────────────────────────────────────────────
    with torch.inference_mode():
        tensors = [frame_to_tensor(f) for f in frames_buffer]
        triplet = torch.stack([t.squeeze(0) for t in tensors], dim=0).unsqueeze(0).to(device)
        output = model(triplet, iters=MEMFOF_ITERS, fmap_cache=fmap_cache)
        forward_flow = output["flow"][-1][:, 1]
        flow_np = forward_flow.squeeze(0).permute(1, 2, 0).cpu().numpy()
        fmap_cache = output["fmap_cache"]
        fmap_cache.pop(0)
        fmap_cache.append(None)

    # ── Initialize on first valid frame ──────────────────────────────────
    if p1_pts is None:
        pts, colors = detect_xfeat(mid_frame)
        p1_pts, p1_colors = pts.copy(), colors.copy()
        p1_trails = [[p.tolist()] for p in p1_pts]
        p2_pts, p2_colors = pts.copy(), colors.copy()
        p2_trails = [[p.tolist()] for p in p2_pts]
        prev_gray = mid_gray.copy()
        frames_buffer.pop(0)
        frame_idx += 1
        # Write a blank-ish first frame
        p1_panel = add_label(panel_bg.copy(), "MEMFOF Only", f"Points: {len(p1_pts)}")
        p2_panel = add_label(panel_bg.copy(), "MEMFOF + LK + RANSAC", f"Points: {len(p2_pts)}")
        out.write(np.hstack([p1_panel, p2_panel]))
        continue

    # ── Panel 1: MEMFOF tracking + RANSAC ─────────────────────────────────
    p1_outliers_frame = 0
    if len(p1_pts) > 0:
        pi = p1_pts.astype(int)
        pi[:, 0] = np.clip(pi[:, 0], 0, PROCESS_W - 1)
        pi[:, 1] = np.clip(pi[:, 1], 0, PROCESS_H - 1)
        flow_at_pts = flow_np[pi[:, 1], pi[:, 0]]
        p1_next = p1_pts + flow_at_pts

        # RANSAC
        if len(p1_pts) >= 8:
            _, rmask = cv2.findHomography(p1_pts, p1_next, cv2.USAC_MAGSAC, RANSAC_REPROJ_THRESH, maxIters=2000, confidence=0.999)
            if rmask is not None:
                inliers = rmask.flatten().astype(bool)
                p1_outliers_frame = int(np.sum(~inliers))
                p1_next = p1_next[inliers]
                p1_colors = p1_colors[inliers]
                p1_trails = [p1_trails[i] for i in range(len(inliers)) if inliers[i]]

        p1_pts = p1_next
        p1_total_outliers += p1_outliers_frame

        # Remove points outside frame or mask
        in_bounds = (
            (p1_pts[:, 0] >= 0) & (p1_pts[:, 0] < PROCESS_W) &
            (p1_pts[:, 1] >= 0) & (p1_pts[:, 1] < PROCESS_H)
        )
        in_mask = filter_by_mask(p1_pts) & in_bounds
        p1_pts = p1_pts[in_mask]
        p1_colors = p1_colors[in_mask]
        p1_trails = [p1_trails[i] for i in range(len(in_mask)) if in_mask[i]]
        for i in range(len(p1_trails)):
            p1_trails[i].append(p1_pts[i].tolist())
            if len(p1_trails[i]) > TRAIL_LENGTH:
                p1_trails[i] = p1_trails[i][-TRAIL_LENGTH:]

    # ── Panel 2: MEMFOF + LK + RANSAC ───────────────────────────────────
    p2_outliers_frame = 0
    if len(p2_pts) > 0 and prev_gray is not None:
        pi = p2_pts.astype(int)
        pi[:, 0] = np.clip(pi[:, 0], 0, PROCESS_W - 1)
        pi[:, 1] = np.clip(pi[:, 1], 0, PROCESS_H - 1)
        init_flow = flow_np[pi[:, 1], pi[:, 0]]
        predicted = (p2_pts + init_flow).astype(np.float32)

        # LK refinement
        prev_pts_lk = p2_pts.reshape(-1, 1, 2).astype(np.float32)
        next_pts_lk, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray, mid_gray,
            prev_pts_lk,
            predicted.reshape(-1, 1, 2),
            winSize=LK_WIN_SIZE,
            maxLevel=LK_MAX_LEVEL,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
        )
        status = status.flatten().astype(bool)

        if np.any(status):
            good_prev = p2_pts[status]
            good_next = next_pts_lk.reshape(-1, 2)[status]
            good_colors = p2_colors[status]
            good_trails = [p2_trails[i] for i in range(len(status)) if status[i]]

            # RANSAC
            if len(good_prev) >= 8:
                _, ransac_mask = cv2.findHomography(
                    good_prev, good_next, cv2.USAC_MAGSAC, RANSAC_REPROJ_THRESH, maxIters=2000, confidence=0.999
                )
                if ransac_mask is not None:
                    inliers = ransac_mask.flatten().astype(bool)
                    p2_outliers_frame = int(np.sum(~inliers))
                    good_next = good_next[inliers]
                    good_colors = good_colors[inliers]
                    good_trails = [good_trails[i] for i in range(len(inliers)) if inliers[i]]

            # Bounds + mask check
            in_bounds = (
                (good_next[:, 0] >= 0) & (good_next[:, 0] < PROCESS_W) &
                (good_next[:, 1] >= 0) & (good_next[:, 1] < PROCESS_H)
            )
            in_mask = filter_by_mask(good_next) & in_bounds
            p2_pts = good_next[in_mask]
            p2_colors = good_colors[in_mask]
            p2_trails = [good_trails[i] for i in range(len(in_mask)) if in_mask[i]]
            for i in range(len(p2_trails)):
                p2_trails[i].append(p2_pts[i].tolist())
                if len(p2_trails[i]) > TRAIL_LENGTH:
                    p2_trails[i] = p2_trails[i][-TRAIL_LENGTH:]
        else:
            p2_pts = np.empty((0, 2), dtype=np.float32)
            p2_colors = np.empty((0, 3), dtype=np.uint8)
            p2_trails = []

    p2_total_outliers += p2_outliers_frame

    # ── Re-inject XFeat points if needed ─────────────────────────────────
    need_reinject = (
        (frame_idx % REINJECT_EVERY == 0) or
        len(p1_pts) < MIN_POINTS or
        len(p2_pts) < MIN_POINTS
    )
    if need_reinject:
        new_pts, new_colors = detect_xfeat(mid_frame)
        if len(new_pts) > 0:
            # Panel 1
            p1_pts = np.vstack([p1_pts, new_pts]) if len(p1_pts) > 0 else new_pts.copy()
            p1_colors = np.vstack([p1_colors, new_colors]) if len(p1_colors) > 0 else new_colors.copy()
            p1_trails.extend([[p.tolist()] for p in new_pts])
            # Panel 2
            p2_pts = np.vstack([p2_pts, new_pts]) if len(p2_pts) > 0 else new_pts.copy()
            p2_colors = np.vstack([p2_colors, new_colors]) if len(p2_colors) > 0 else new_colors.copy()
            p2_trails.extend([[p.tolist()] for p in new_pts])

    prev_gray = mid_gray.copy()

    # ── Draw ─────────────────────────────────────────────────────────────
    vis1 = draw_trails(panel_bg.copy(), p1_trails, p1_colors, scale_x, scale_y)
    vis2 = draw_trails(panel_bg.copy(), p2_trails, p2_colors, scale_x, scale_y)

    p1_out = add_label(vis1, "XFeat + MEMFOF + MAGSAC++",
                       f"Pts: {len(p1_pts)} | Frame outliers: {p1_outliers_frame} | Total: {p1_total_outliers}")
    p2_out = add_label(vis2, "XFeat + MEMFOF + LK + MAGSAC++",
                       f"Pts: {len(p2_pts)} | Frame outliers: {p2_outliers_frame} | Total: {p2_total_outliers}")

    out.write(np.hstack([p1_out, p2_out]))

    frames_buffer.pop(0)
    frame_idx += 1

    if frame_idx % 20 == 0:
        elapsed = time.time() - t_start
        fps_proc = (frame_idx - 2) / elapsed if elapsed > 0 else 0
        eta = (max_frames - frame_idx) / fps_proc if fps_proc > 0 else 0
        print(f"  Frame {frame_idx}/{max_frames} | {fps_proc:.1f} fps | "
              f"P1: {len(p1_pts)} pts ({p1_total_outliers} outliers), "
              f"P2: {len(p2_pts)} pts ({p2_total_outliers} outliers) | ETA {eta:.0f}s")

cap.release()
out.release()
elapsed_total = time.time() - t_start
print(f"\nDone! {frame_idx} frames in {elapsed_total:.1f}s")
print(f"P1 (MEMFOF only) total outliers: {p1_total_outliers}")
print(f"P2 (MEMFOF+LK+RANSAC) total outliers: {p2_total_outliers}")
print(f"Output: {OUTPUT_PATH}")
