"""
Real-Time Computer Vision Detector for 8-Ball Pool Overlay.
Optimized for 30+ FPS (< 15ms/frame even on 1920x1080):
- Fast Win32 GDI BitBlt capture
- Smart downsampling for sub-15ms ball & aim-line detection
- Joint Cue-Ball + Aim-Line verification (never confuses striped balls with cue ball)
- Automatic Spin/English detection from the top-right cue ball icon
"""

from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from PIL import ImageGrab
from scipy import ndimage

from physics import Ball, TableGeometry, Vec2

SRCCOPY = 0x00CC0020
DIB_RGB_COLORS = 0
BI_RGB = 0


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", ctypes.c_uint32),
        ("biWidth", ctypes.c_int32),
        ("biHeight", ctypes.c_int32),
        ("biPlanes", ctypes.c_uint16),
        ("biBitCount", ctypes.c_uint16),
        ("biCompression", ctypes.c_uint32),
        ("biSizeImage", ctypes.c_uint32),
        ("biXPelsPerMeter", ctypes.c_int32),
        ("biYPelsPerMeter", ctypes.c_int32),
        ("biClrUsed", ctypes.c_uint32),
        ("biClrImportant", ctypes.c_uint32),
    ]


user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32


@dataclass
class VisionResult:
    cue_pos: Optional[Vec2]
    aim_dir: Optional[Vec2]
    balls: List[Ball]
    confidence: float
    spin_side: Optional[float] = None
    spin_follow: Optional[float] = None


def rgb_to_hsv_fast(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RGB [0..255] -> H [0..180), S [0..255], V [0..255]."""
    arr = rgb.astype(np.float32) * (1.0 / 255.0)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    df = mx - mn

    h = np.zeros_like(mx)
    mask = df > 1e-5
    rm = mask & (mx == r)
    gm = mask & (mx == g)
    bm = mask & (mx == b)

    h[rm] = ((g[rm] - b[rm]) / df[rm]) % 6.0
    h[gm] = ((b[gm] - r[gm]) / df[gm]) + 2.0
    h[bm] = ((r[bm] - g[bm]) / df[bm]) + 4.0
    h = (h * 30.0).astype(np.uint8)

    s = np.zeros_like(mx)
    nz = mx > 1e-5
    s[nz] = (df[nz] / mx[nz]) * 255.0
    v = (mx * 255.0).astype(np.uint8)
    return h, s.astype(np.uint8), v


def detect_power_bar(img_rgb: np.ndarray) -> Optional[float]:
    """
    Reads the shot-power gauge that sits just left of the table.

    The gauge is a vertical slot and the cue stick slides down inside it as the
    player pulls back. The stick's white tip sits exactly on the fill line, so
    the tip's height is the power. Reading the tip is far steadier than
    thresholding the gradient, which dims and brightens with the game state.

    Returns 0.0..1.0, or None when the gauge is not on screen (spin panel open,
    opponent's turn, menu screens).
    """
    h, w = img_rgb.shape[:2]
    if w < 300 or h < 200:
        return None

    # The gauge lives in a narrow band down the far left of the window.
    x1, x2 = int(w * 0.020), int(w * 0.085)
    y1, y2 = int(h * 0.380), int(h * 0.790)
    band = img_rgb[y1:y2, x1:x2]
    if band.size == 0:
        return None

    mn = band.min(axis=2).astype(np.int16)
    mx = band.max(axis=2).astype(np.int16)
    white = (mn > 150) & ((mx - mn) < 50)
    labeled, n = ndimage.label(white)
    if n == 0:
        return None

    band_h = band.shape[0]
    frame_top: Optional[float] = None
    frame_bottom: Optional[float] = None
    tip_y: Optional[float] = None
    tip_size = 0

    for lbl in range(1, n + 1):
        ys, _xs = np.where(labeled == lbl)
        if ys.size < 8:
            continue
        height = int(ys.max() - ys.min() + 1)
        if height > band_h * 0.5:
            # the bright chrome rails that frame the slot
            top = float(ys.min())
            bottom = float(ys.max())
            frame_top = top if frame_top is None else min(frame_top, top)
            frame_bottom = bottom if frame_bottom is None else max(frame_bottom, bottom)
            continue
        if ys.size > tip_size:
            tip_size = int(ys.size)
            tip_y = float(ys.mean())

    if tip_y is None or frame_top is None or frame_bottom is None:
        return None

    span = frame_bottom - frame_top
    if span < 40:
        return None
    # The tip travels between just inside the top of the frame and just inside
    # the bottom; these fractions were measured on the desktop client.
    slot_top = frame_top + span * 0.036
    slot_bottom = frame_top + span * 0.928
    power = (tip_y - slot_top) / max(1.0, (slot_bottom - slot_top))
    return float(max(0.0, min(1.0, power)))


# Local felt test (see analyze_table). Colours are 0..255 RGB.
FELT_SEED_HUE_TOL = 7       # hue distance for pixels trusted as felt
FELT_LOCAL_DIST = 55.0      # max RGB distance from the local felt colour to count as felt
BALL_MAX_ELONGATION = 3.6   # a longer, thinner blob than this is the cue stick
BALL_MIN_CONTRAST = 40.0    # min RGB distance between a ball's centre and the felt just outside it


class ScreenVision:
    def capture_region(self, left: int, top: int, width: int, height: int) -> Optional[np.ndarray]:
        """Captures a screen region as an RGB numpy array (H, W, 3)."""
        if width <= 10 or height <= 10:
            return None
        w, h = int(width), int(height)
        x, y = int(left), int(top)

        hdc_screen = None
        hdc_mem = None
        hbmp = None
        try:
            hdc_screen = user32.GetDC(0)
            hdc_mem = gdi32.CreateCompatibleDC(hdc_screen)
            hbmp = gdi32.CreateCompatibleBitmap(hdc_screen, w, h)
            old_obj = gdi32.SelectObject(hdc_mem, hbmp)

            gdi32.BitBlt(hdc_mem, 0, 0, w, h, hdc_screen, x, y, SRCCOPY)

            bmi = BITMAPINFOHEADER()
            bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
            bmi.biWidth = w
            bmi.biHeight = -h
            bmi.biPlanes = 1
            bmi.biBitCount = 32
            bmi.biCompression = BI_RGB

            buf = np.empty((h, w, 4), dtype=np.uint8)
            gdi32.GetDIBits(
                hdc_mem, hbmp, 0, h, buf.ctypes.data_as(ctypes.c_void_p),
                ctypes.byref(bmi), DIB_RGB_COLORS
            )
            gdi32.SelectObject(hdc_mem, old_obj)
            return buf[:, :, 2::-1].copy()
        except Exception:
            try:
                img = ImageGrab.grab(bbox=(x, y, x + w, y + h), all_screens=True)
                return np.asarray(img, dtype=np.uint8)[:, :, :3]
            except Exception:
                return None
        finally:
            if hbmp:
                gdi32.DeleteObject(hbmp)
            if hdc_mem:
                gdi32.DeleteDC(hdc_mem)
            if hdc_screen:
                user32.ReleaseDC(0, hdc_screen)

    def auto_detect_table(self, img_rgb: np.ndarray) -> Optional[TableGeometry]:
        """
        Detects the inner playable felt rectangle by finding the dominant
        saturated felt color in the central region of the image.
        """
        h, w = img_rgb.shape[:2]
        if h < 150 or w < 250:
            return None

        step = max(2, int(round(w / 480)))
        small = img_rgb[::step, ::step]
        sh, sw = small.shape[:2]
        h_ch, s_ch, v_ch = rgb_to_hsv_fast(small)

        cy1, cy2 = int(sh * 0.35), int(sh * 0.65)
        cx1, cx2 = int(sw * 0.30), int(sw * 0.70)
        c_h = h_ch[cy1:cy2, cx1:cx2]
        c_s = s_ch[cy1:cy2, cx1:cx2]
        c_v = v_ch[cy1:cy2, cx1:cx2]

        valid_mask = (c_s > 55) & (c_v > 75)
        valid_hues = c_h[valid_mask]
        if valid_hues.size < 100:
            return None

        dom_hue = int(np.argmax(np.bincount(valid_hues, minlength=180)))
        felt_samples = valid_mask & (np.abs(c_h.astype(np.int16) - dom_hue) <= 10)
        med_s = float(np.median(c_s[felt_samples])) if felt_samples.any() else 150.0
        med_v = float(np.median(c_v[felt_samples])) if felt_samples.any() else 150.0

        hue_diff = np.abs(h_ch.astype(np.int16) - dom_hue)
        hue_diff = np.minimum(hue_diff, 180 - hue_diff)
        s_diff = np.abs(s_ch.astype(np.int16) - med_s)
        v_diff = np.abs(v_ch.astype(np.int16) - med_v)
        felt_mask = (hue_diff <= 14) & (s_diff <= 80) & (v_diff <= 70) & (v_ch > 65)

        k = max(5, int(min(sw, sh) * 0.03) | 1)
        closed = ndimage.binary_closing(felt_mask, structure=np.ones((k, k), dtype=bool))
        labeled, num_features = ndimage.label(closed)
        if num_features == 0:
            return None

        sizes = np.bincount(labeled.ravel())
        sizes[0] = 0
        best_label = int(np.argmax(sizes))
        if sizes[best_label] < (sw * sh * 0.14):
            return None

        ys, xs = np.where(labeled == best_label)
        x1, x2 = int(xs.min()) * step, int(xs.max()) * step
        y1, y2 = int(ys.min()) * step, int(ys.max()) * step

        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        pad_x = max(2.0, bw * 0.008)
        pad_y = max(2.0, bh * 0.012)
        ball_r = max(7.0, bw / 60.0)
        pocket_r = ball_r * 1.72

        return TableGeometry(
            left=float(x1 + pad_x),
            top=float(y1 + pad_y),
            right=float(x2 - pad_x),
            bottom=float(y2 - pad_y),
            ball_radius=ball_r,
            pocket_radius=pocket_r,
        )

    def detect_spin_icon(self, img_rgb: np.ndarray) -> Tuple[Optional[float], Optional[float]]:
        """
        Reads the Spin/English cue-ball icon in the top-right corner of the game window.
        Returns (spin_side, spin_follow) in [-1.0, +1.0] or (None, None) if not found.
        """
        h, w = img_rgb.shape[:2]
        if w < 300 or h < 200:
            return None, None

        rx1, rx2 = int(w * 0.87), w
        ry1, ry2 = 0, int(h * 0.24)
        roi = img_rgb[ry1:ry2, rx1:rx2]
        if roi.size == 0:
            return None, None

        h_ch, s_ch, v_ch = rgb_to_hsv_fast(roi)
        # White cue ball icon (bright & low saturation)
        white_icon = (s_ch < 55) & (v_ch > 180)
        # Fill small red dot hole inside the white icon
        closed = ndimage.binary_fill_holes(white_icon)
        labeled, n = ndimage.label(closed)
        if n == 0:
            return None, None

        sizes = np.bincount(labeled.ravel())
        sizes[0] = 0
        best_lbl = int(np.argmax(sizes))
        area = int(sizes[best_lbl])
        # Icon radius is roughly 1.5%..4% of window width
        min_area = math.pi * (w * 0.012) ** 2
        max_area = math.pi * (w * 0.055) ** 2
        if not (min_area <= area <= max_area):
            return None, None

        ys, xs = np.where(labeled == best_lbl)
        cx = float(xs.mean())
        cy = float(ys.mean())
        icon_r = math.sqrt(area / math.pi) * 0.82
        if icon_r < 6.0:
            return None, None

        # Red dot inside the icon
        red_mask = ((h_ch <= 12) | (h_ch >= 165)) & (s_ch > 110) & (v_ch > 100) & (labeled == best_lbl)
        ry_pts, rx_pts = np.where(red_mask)
        if rx_pts.size < 2:
            # Unknown, not centre: returning 0.0 reset the user's spin every
            # time the red dot was missed. None tells the caller to keep the
            # last value it saw.
            return None, None

        dot_x = float(rx_pts.mean())
        dot_y = float(ry_pts.mean())
        sx = max(-1.0, min(1.0, (dot_x - cx) / icon_r))
        sy = max(-1.0, min(1.0, (cy - dot_y) / icon_r))  # up = +1 (topspin)
        if abs(sx) < 0.06:
            sx = 0.0
        if abs(sy) < 0.06:
            sy = 0.0
        return sx, sy

    def analyze_table(self, img_rgb: np.ndarray, table: TableGeometry) -> VisionResult:
        """
        Detects balls, cue ball, aiming guideline, and top-right spin icon.
        Downsamples table crop to ~640px wide so it runs in ~10-15ms.
        """
        h, w = img_rgb.shape[:2]
        r = table.ball_radius
        x1 = max(0, int(table.left - r))
        y1 = max(0, int(table.top - r))
        x2 = min(w, int(table.right + r))
        y2 = min(h, int(table.bottom + r))
        if x2 - x1 < 40 or y2 - y1 < 40:
            return VisionResult(None, None, [], 0.0)

        crop_full = img_rgb[y1:y2, x1:x2]
        cw = crop_full.shape[1]
        step = max(1, int(round(cw / 420.0)))
        crop = crop_full[::step, ::step] if step > 1 else crop_full
        rs = r / step  # scaled ball radius

        h_ch, s_ch, v_ch = rgb_to_hsv_fast(crop)

        # 1. Estimate the felt mask LOCALLY. A global colour window cannot work: the
        # spotlight washes the centre of the felt out (saturation ~115 vs ~170 at the
        # rails) while a blue ball has nearly the felt's hue. Instead, take only pixels
        # that are clearly felt-hued as seeds, spread them into a smooth local felt
        # colour, and call a pixel "not felt" when it differs from the felt colour
        # right around it. The gradient is followed; a blue ball still stands out.
        valid_mask = (s_ch > 50) & (v_ch > 70)
        valid_hues = h_ch[valid_mask]
        if valid_hues.size > 80:
            dom_hue = int(np.argmax(np.bincount(valid_hues, minlength=180)))
            hue_diff = np.abs(h_ch.astype(np.int16) - dom_hue)
            hue_diff = np.minimum(hue_diff, 180 - hue_diff)
            seed = ((hue_diff <= FELT_SEED_HUE_TOL) & (s_ch > 60) & (v_ch > 68)).astype(np.float32)
            sigma = max(3.0, rs * 2.5)
            den = ndimage.gaussian_filter(seed, sigma)
            crop_f = crop.astype(np.float32)
            bg = np.stack(
                [ndimage.gaussian_filter(crop_f[..., c] * seed, sigma) for c in range(3)], axis=-1
            ) / np.maximum(den[..., None], 1e-3)
            local_dist = np.sqrt(((crop_f - bg) ** 2).sum(axis=-1))
            felt_mask = (local_dist <= FELT_LOCAL_DIST) & (den > 0.04)
            # Ignore our own Neon Cyan overlay pixels so they are never treated as balls
            cyan_overlay = (h_ch >= 84) & (h_ch <= 100) & (s_ch > 185) & (v_ch > 180)
            felt_mask = felt_mask | cyan_overlay
            # The cushion lip sits on the edge of the rectangle. Ignore a thin band
            # along it (less than a ball radius) so it cannot fuse with a ball by the rail.
            yy_c, xx_c = np.mgrid[0:crop.shape[0], 0:crop.shape[1]]
            gx_c = xx_c * step + x1
            gy_c = yy_c * step + y1
            edge = r * 0.7
            outside = (gx_c < table.left + edge) | (gx_c > table.right - edge) | (gy_c < table.top + edge) | (gy_c > table.bottom - edge)
            felt_mask = felt_mask | outside
        else:
            felt_mask = np.zeros(crop.shape[:2], dtype=bool)

        # 2. Detect Object Balls + White Cue Ball Candidates via Distance Transform
        non_felt = ~felt_mask
        k_thin = max(3, int(rs * 0.80) | 1)
        yy2, xx2 = np.ogrid[-k_thin // 2 + 1:k_thin // 2 + 1, -k_thin // 2 + 1:k_thin // 2 + 1]
        small_circ = (xx2 * xx2 + yy2 * yy2) <= (k_thin * 0.5) ** 2
        clean_blobs = ndimage.binary_opening(non_felt, structure=small_circ)

        dist_map = ndimage.distance_transform_edt(clean_blobs)
        labeled_blobs, _ = ndimage.label(clean_blobs)
        win_size = max(5, int(rs * 1.55) | 1)
        local_max = (dist_map == ndimage.maximum_filter(dist_map, size=win_size)) & (dist_map >= rs * 0.55)
        peak_ys, peak_xs = np.where(local_max)

        pockets = table.pockets()
        candidates: List[Tuple[float, float, float, float, Tuple[int, int, int]]] = []
        for py, px in zip(peak_ys, peak_xs):
            gx = float(px * step + x1)
            gy = float(py * step + y1)
            if not (table.left + r * 0.65 <= gx <= table.right - r * 0.65 and
                    table.top + r * 0.65 <= gy <= table.bottom - r * 0.65):
                continue
            if any(math.hypot(gx - p.x, gy - p.y) < table.pocket_radius * 1.05 for p in pockets):
                continue
            if any(math.hypot(gx - cx, gy - cy) < r * 1.60 for cx, cy, _, _, _ in candidates):
                continue

            # Measure whiteness & solidity inside ball patch to reject thin lines / shadows
            pr_i = max(2, int(rs * 0.72))
            sy1, sy2 = max(0, py - pr_i), min(crop.shape[0], py + pr_i + 1)
            sx1, sx2 = max(0, px - pr_i), min(crop.shape[1], px + pr_i + 1)
            solid_frac = float(clean_blobs[sy1:sy2, sx1:sx2].mean())
            if solid_frac < 0.42:
                continue
            patch_h = h_ch[sy1:sy2, sx1:sx2]
            patch_s = s_ch[sy1:sy2, sx1:sx2]
            patch_v = v_ch[sy1:sy2, sx1:sx2]
            white_frac = float(((patch_s < 55) & (patch_v > 195)).mean())
            med_bh = float(np.median(patch_h))
            med_bs = float(np.median(patch_s))
            med_bv = float(np.median(patch_v))

            # Reject dark felt corner shadows (same hue as felt, high sat, low-mid val, no white center)
            if valid_hues.size > 80:
                h_d = min(abs(med_bh - dom_hue), 180.0 - abs(med_bh - dom_hue))
                if h_d <= 13.0 and med_bs > 85.0 and med_bv < 145.0 and white_frac < 0.05:
                    continue

            dist_ratio = float(dist_map[py, px]) / max(1.0, rs)

            # Local contrast: the centre disk must differ from the felt right around
            # the ball. Felt, spotlight and shadow differ from their surroundings by
            # almost nothing; a ball (even a blue one) does.
            contrast, inner_rgb = self._ring_contrast(crop, px, py, rs)
            # Compactness: a ball is a round blob; the cue stick is a long thin one.
            compact = self._blob_compactness(labeled_blobs, px, py, rs)
            elong = self._blob_elongation(labeled_blobs, px, py, rs)
            if contrast < BALL_MIN_CONTRAST or compact < 0.5 or dist_ratio < 0.6:
                continue
            if elong > BALL_MAX_ELONGATION:
                continue  # long thin object: the cue stick, never a ball

            rgb = crop[sy1:sy2, sx1:sx2].mean(axis=(0, 1))
            color = (int(rgb[0]), int(rgb[1]), int(rgb[2]))
            candidates.append((gx, gy, white_frac, dist_ratio, color))

        # 3. Jointly identify Cue Ball & Aiming Line among top white candidates
        aim_white = (s_ch < 48) & (v_ch > 212)
        cue_pos: Optional[Vec2] = None
        aim_dir: Optional[Vec2] = None
        best_confidence = 0.0

        # Sort candidates by whiteness descending, test top 3 pure-white candidates for an aiming ray
        sorted_cands = sorted(candidates, key=lambda c: c[2], reverse=True)
        best_joint = -1.0
        for gx, gy, wfrac, dratio, _ in sorted_cands[:3]:
            if wfrac < 0.34 or dratio < 0.55:
                continue
            cx_s = (gx - x1) / step
            cy_s = (gy - y1) / step
            d_dir, conf = self._detect_aim_direction(aim_white, cx_s, cy_s, rs)
            joint_score = wfrac * 1.4 + (conf * 0.9 if d_dir is not None else 0.0)
            if joint_score > best_joint:
                best_joint = joint_score
                cue_pos = Vec2(gx, gy)
                aim_dir = d_dir
                best_confidence = conf

        # Fallback if no aiming ray was found (e.g. opponent turn or not aiming yet)
        if cue_pos is None and sorted_cands and sorted_cands[0][2] >= 0.35 and sorted_cands[0][3] >= 0.65:
            cue_pos = Vec2(sorted_cands[0][0], sorted_cands[0][1])

        balls: List[Ball] = []
        next_id = 1
        for gx, gy, _, _, color in candidates:
            if cue_pos is not None and math.hypot(gx - cue_pos.x, gy - cue_pos.y) < r * 1.2:
                continue
            balls.append(Ball(id=next_id, pos=Vec2(gx, gy), is_cue=False, color=color))
            next_id += 1

        spin_side, spin_follow = self.detect_spin_icon(img_rgb)

        return VisionResult(
            cue_pos=cue_pos,
            aim_dir=aim_dir,
            balls=balls,
            confidence=best_confidence,
            spin_side=spin_side,
            spin_follow=spin_follow,
        )

    @staticmethod
    def _ring_contrast(crop: np.ndarray, px: int, py: int, rs: float):
        """RGB distance between the median colour of the inner disk (0.6 r) and of
        the ring just outside the ball (1.15 to 1.6 r)."""
        outer = int(math.ceil(rs * 1.6)) + 1
        y1, y2 = max(0, py - outer), min(crop.shape[0], py + outer + 1)
        x1, x2 = max(0, px - outer), min(crop.shape[1], px + outer + 1)
        win = crop[y1:y2, x1:x2].reshape(-1, 3).astype(np.float32)
        yy, xx = np.mgrid[y1:y2, x1:x2]
        d = np.hypot(yy - py, xx - px).reshape(-1)
        inner = win[d <= rs * 0.6]
        ring = win[(d >= rs * 1.15) & (d <= rs * 1.6)]
        if inner.shape[0] < 3 or ring.shape[0] < 6:
            return 0.0, (0.0, 0.0, 0.0)
        inner_med = np.median(inner, axis=0)
        contrast = float(np.linalg.norm(inner_med - np.median(ring, axis=0)))
        return contrast, (float(inner_med[0]), float(inner_med[1]), float(inner_med[2]))

    @staticmethod
    def _blob_elongation(labeled: np.ndarray, px: int, py: int, rs: float) -> float:
        """Length / width of the blob under (px, py) within 4 r of it (PCA). A ball, even
        touching another ball, is about 1 to 2.5; a cue stick running through is much more."""
        lab = labeled[py, px]
        if lab == 0:
            return 1.0
        win_r = int(math.ceil(rs * 4.0))
        y1, y2 = max(0, py - win_r), min(labeled.shape[0], py + win_r + 1)
        x1, x2 = max(0, px - win_r), min(labeled.shape[1], px + win_r + 1)
        comp = labeled[y1:y2, x1:x2] == lab
        yy, xx = np.mgrid[y1:y2, x1:x2]
        keep = comp & (np.hypot(yy - py, xx - px) <= rs * 4.0)
        if keep.sum() < 6:
            return 1.0
        pts = np.stack([xx[keep], yy[keep]], axis=1).astype(np.float64)
        ev = np.linalg.eigvalsh(np.cov(pts.T))
        return float(math.sqrt(max(ev[1], 1e-9) / max(ev[0], 1e-9)))

    @staticmethod
    def _blob_compactness(labeled: np.ndarray, px: int, py: int, rs: float) -> float:
        """Share of the blob under (px, py), within 2.2 r of it, that lies inside a
        ball-sized disk (1.3 r). About 1 for an isolated ball, low for a stick."""
        lab = labeled[py, px]
        if lab == 0:
            return 0.0
        win_r = int(math.ceil(rs * 2.2))
        y1, y2 = max(0, py - win_r), min(labeled.shape[0], py + win_r + 1)
        x1, x2 = max(0, px - win_r), min(labeled.shape[1], px + win_r + 1)
        comp = labeled[y1:y2, x1:x2] == lab
        yy, xx = np.mgrid[y1:y2, x1:x2]
        d = np.hypot(yy - py, xx - px)
        total = float(comp[d <= rs * 2.2].sum())
        if total <= 0:
            return 0.0
        return float(comp[d <= rs * 1.3].sum()) / total

    def _detect_aim_direction(
        self,
        white_mask: np.ndarray,
        cx: float,
        cy: float,
        r: float,
    ) -> Tuple[Optional[Vec2], float]:
        mh, mw = white_mask.shape[:2]
        dists = np.linspace(r * 2.0, r * 11.5, 28)
        weights = np.linspace(1.4, 0.7, 28).astype(np.float32)

        angles_deg = np.arange(0.0, 360.0, 1.0)
        best_angle, coarse_score = self._score_angles_with_score(
            white_mask, mw, mh, cx, cy, angles_deg, dists, weights
        )
        if coarse_score <= 0.0:
            return None, 0.0

        fine_angles = np.linspace(best_angle - 2.0, best_angle + 2.0, 41)
        refined_angle, best_score = self._score_angles_with_score(
            white_mask, mw, mh, cx, cy, fine_angles, dists, weights
        )
        if best_score < 0.22:
            return None, best_score

        rad = math.radians(refined_angle)
        return Vec2(math.cos(rad), math.sin(rad)), float(best_score)

    @staticmethod
    def _score_angles_with_score(
        mask: np.ndarray,
        mw: int,
        mh: int,
        cx: float,
        cy: float,
        angles_deg: np.ndarray,
        dists: np.ndarray,
        weights: np.ndarray,
    ) -> Tuple[float, float]:
        rads = np.deg2rad(angles_deg)[:, None]
        d = dists[None, :]
        xs = np.round(cx + np.cos(rads) * d).astype(np.int32)
        ys = np.round(cy + np.sin(rads) * d).astype(np.int32)

        in_bounds = (xs >= 0) & (xs < mw) & (ys >= 0) & (ys < mh)
        xs_c = np.clip(xs, 0, mw - 1)
        ys_c = np.clip(ys, 0, mh - 1)

        hits = mask[ys_c, xs_c] & in_bounds
        scores = (hits * weights[None, :]).sum(axis=1) / weights.sum()
        idx = int(np.argmax(scores))
        return float(angles_deg[idx]), float(scores[idx])


# How far back the cue stick is pulled at full power, in cue-ball radii.
# NOT MEASURED. This is a placeholder: it must be calibrated against a
# screenshot of a real full-power pull on the web build (8ballpool.com).
MAX_PULL_RADII = 1.5


def detect_cue_pull(
    img_rgb: np.ndarray,
    table: TableGeometry,
    cue_pos: Optional[Vec2],
    aim_dir: Optional[Vec2],
) -> Optional[float]:
    """
    Reads shot power from how far the cue stick is pulled back from the cue ball.

    Used when the game has no power gauge (the web build). The stick is a long,
    thin, light-brown shape lying behind the cue ball, opposite the aim
    direction. We walk back along that line, find where the stick starts (its
    tip), and measure the centre-to-tip distance d. At rest the tip touches the
    ball (d = radius), so pull = d - radius = 0. The result is
    pull / (MAX_PULL_RADII * radius), clamped to 0..1.

    Returns None when there is no cue ball or aim direction, or when no stick is
    found along the aim line, so callers never get a made-up number.
    """
    if cue_pos is None or aim_dir is None:
        return None
    n = aim_dir.length()
    if n < 1e-6:
        return None
    r = float(table.ball_radius)
    h, w = img_rgb.shape[:2]
    ux, uy = -aim_dir.x / n, -aim_dir.y / n      # unit vector pointing back from the ball
    px, py = -uy, ux                              # perpendicular

    ts = np.arange(float(int(0.4 * r)), 16.0 * r, 0.5)
    offs = np.linspace(-0.4 * r, 0.4 * r, 5)
    xs = cue_pos.x + ux * ts[:, None] + px * offs[None, :]
    ys = cue_pos.y + uy * ts[:, None] + py * offs[None, :]
    xi = np.round(xs).astype(np.int32)
    yi = np.round(ys).astype(np.int32)
    inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    px_rgb = img_rgb[np.clip(yi, 0, h - 1), np.clip(xi, 0, w - 1)].astype(np.int16)
    red, grn, blu = px_rgb[..., 0], px_rgb[..., 1], px_rgb[..., 2]
    # Light brown / wood: red clearly above blue, red >= green >= blue, bright enough.
    # These colour limits are a first guess from the desktop art, not measured on the web build.
    wood = (red > 140) & ((red - blu) > 50) & (red >= grn + 10) & (grn >= blu) & inside
    present = wood.mean(axis=1) >= 0.6

    # Bridge gaps of up to a few pixels (stick highlights), then take the first long run.
    bridged = ndimage.binary_closing(present, structure=np.ones(9, dtype=bool))
    labeled, count = ndimage.label(bridged)
    min_len = 4.0 * r
    for lbl in range(1, count + 1):
        idx = np.where(labeled == lbl)[0]
        if idx.size < min_len:
            continue
        own = idx[present[idx]]
        if own.size == 0:
            continue
        d = float(ts[own[0]])
        pull = max(0.0, d - r)
        return float(max(0.0, min(1.0, pull / (MAX_PULL_RADII * r))))
    return None


# A cue-pull reading at or above this is treated as "out of calibration" and
# discarded. MAX_PULL_RADII is an uncalibrated guess, so a stick that simply
# rests farther from the ball than guessed would otherwise pin power at 100%
# for every frame. Returning None sends the caller back to the drag pad.
CUE_PULL_UNTRUSTED_ABOVE = 0.98


def read_shot_power_source(
    img_rgb: np.ndarray,
    table: Optional[TableGeometry],
    cue_pos: Optional[Vec2],
    aim_dir: Optional[Vec2],
) -> Tuple[Optional[float], str]:
    """Shot power 0..1 and where it came from: "gauge", "pull" or "none".

    The game's gauge is used when on screen, else the cue-stick pull. Returns
    (None, "none") when neither can be read.
    """
    power = detect_power_bar(img_rgb)
    if power is not None:
        return power, "gauge"
    if table is None:
        return None, "none"
    pull = detect_cue_pull(img_rgb, table, cue_pos, aim_dir)
    if pull is None or pull >= CUE_PULL_UNTRUSTED_ABOVE:
        return None, "none"
    return pull, "pull"


def read_shot_power(
    img_rgb: np.ndarray,
    table: Optional[TableGeometry],
    cue_pos: Optional[Vec2],
    aim_dir: Optional[Vec2],
) -> Optional[float]:
    """Shot power 0..1: the game's gauge when on screen, else the cue-stick pull.

    Returns None when neither can be read.
    """
    return read_shot_power_source(img_rgb, table, cue_pos, aim_dir)[0]


# Below this share of felt-coloured pixels inside the table rectangle the frame
# is not a table view (menu, shop, cue selection) and nothing should be drawn.
FELT_MIN_COVERAGE = 0.45


def felt_coverage(
    img_rgb: np.ndarray,
    table: TableGeometry,
    ref_hue: Optional[int] = None,
) -> Tuple[float, Optional[int]]:
    """Share of the table rectangle that is felt-coloured, and the felt hue used.

    With no reference hue the dominant hue of the rectangle is used (so the
    first frame of a table view sets it). Pass the remembered hue afterwards so
    a menu that happens to be one flat colour is not mistaken for felt.
    """
    h, w = img_rgb.shape[:2]
    x1, x2 = max(0, int(table.left)), min(w, int(table.right))
    y1, y2 = max(0, int(table.top)), min(h, int(table.bottom))
    if x2 - x1 < 40 or y2 - y1 < 40:
        return 0.0, ref_hue
    crop = img_rgb[y1:y2:4, x1:x2:4]
    h_ch, s_ch, v_ch = rgb_to_hsv_fast(crop)
    valid = (s_ch > 50) & (v_ch > 70)
    if ref_hue is None:
        if int(valid.sum()) < 80:
            return 0.0, None
        ref_hue = int(np.argmax(np.bincount(h_ch[valid].astype(np.int64), minlength=180)))
    hd = np.abs(h_ch.astype(np.int16) - int(ref_hue))
    hd = np.minimum(hd, 180 - hd)
    return float(((hd <= 14) & valid).mean()), int(ref_hue)
