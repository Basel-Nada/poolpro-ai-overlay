"""
Win32 Per-Pixel Alpha Layered Overlay Renderer.
Renders anti-aliased, glowing vector trajectories, ghost balls, pocket locks,
and stopping-position markers directly over the game window using UpdateLayeredWindow.
"""

from __future__ import annotations

import ctypes
import math
import time
import tkinter as tk
from typing import Callable, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from physics import ShotOpportunity, SimulationResult, TableGeometry, Vec2
from vision import VisionResult

# Win32 constants
GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOPMOST = 0x00000008
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
WDA_EXCLUDEFROMCAPTURE = 0x00000011

HWND_TOPMOST = -1
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020

ULW_ALPHA = 0x00000002
AC_SRC_OVER = 0x00
AC_SRC_ALPHA = 0x01
DIB_RGB_COLORS = 0
BI_RGB = 0


class POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class SIZE(ctypes.Structure):
    _fields_ = [("cx", ctypes.c_long), ("cy", ctypes.c_long)]


class BLENDFUNCTION(ctypes.Structure):
    _fields_ = [
        ("BlendOp", ctypes.c_byte),
        ("BlendFlags", ctypes.c_byte),
        ("SourceConstantAlpha", ctypes.c_byte),
        ("AlphaFormat", ctypes.c_byte),
    ]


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


class LayeredOverlay(tk.Toplevel):
    """Borderless, topmost, per-pixel alpha Win32 layered window."""

    def __init__(
        self,
        master: tk.Misc,
        on_left_click: Optional[Callable[[int, int], None]] = None,
        on_mouse_move: Optional[Callable[[int, int], None]] = None,
        on_mouse_wheel: Optional[Callable[[int], None]] = None,
    ) -> None:
        super().__init__(master)
        self.overrideredirect(True)
        self.attributes("-topmost", True)
        self.configure(bg="black")

        self._ov_x = 0
        self._ov_y = 0
        self._ov_w = 1280
        self._ov_h = 720
        self.geometry(f"{self._ov_w}x{self._ov_h}+{self._ov_x}+{self._ov_y}")

        self._on_left_click = on_left_click
        self._on_mouse_move = on_mouse_move
        self._on_mouse_wheel = on_mouse_wheel
        self._click_through = True
        self._mouse_pos: Optional[Tuple[int, int]] = None

        self.bind("<Button-1>", self._handle_click)
        self.bind("<Motion>", self._handle_motion)
        self.bind("<B1-Motion>", self._handle_motion)
        self.bind("<MouseWheel>", self._handle_wheel)

        self.update_idletasks()
        wid = self.winfo_id()
        parent = user32.GetParent(wid)
        self._hwnd = parent if parent else wid
        self._apply_ex_style()
        self._exclude_from_capture()

        try:
            self._font_sm = ImageFont.truetype("segoeui.ttf", 12)
            self._font_md = ImageFont.truetype("segoeuib.ttf", 14)
            self._font_lg = ImageFont.truetype("segoeuib.ttf", 18)
        except Exception:
            self._font_sm = ImageFont.load_default()
            self._font_md = ImageFont.load_default()
            self._font_lg = ImageFont.load_default()

    def _apply_ex_style(self) -> None:
        style = user32.GetWindowLongW(self._hwnd, GWL_EXSTYLE)
        style |= WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
        if self._click_through:
            style |= WS_EX_TRANSPARENT
        else:
            style &= ~WS_EX_TRANSPARENT
        user32.SetWindowLongW(self._hwnd, GWL_EXSTYLE, style)
        user32.SetWindowPos(
            self._hwnd, HWND_TOPMOST, 0, 0, 0, 0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED
        )

    def _exclude_from_capture(self) -> None:
        """Keep this window out of screen captures (Windows 10 2004+).

        Without this, BitBlt captures our own overlay drawing and the vision
        pass can mistake our lines and rings for balls. Fails silently on
        older Windows builds that do not support the call.
        """
        try:
            user32.SetWindowDisplayAffinity(self._hwnd, WDA_EXCLUDEFROMCAPTURE)
        except Exception:
            pass

    def set_click_through(self, enabled: bool) -> None:
        if self._click_through != enabled:
            self._click_through = enabled
            self._apply_ex_style()

    def set_bounds(self, x: int, y: int, w: int, h: int) -> None:
        w = max(100, int(w))
        h = max(100, int(h))
        if (x, y, w, h) != (self._ov_x, self._ov_y, self._ov_w, self._ov_h):
            self._ov_x, self._ov_y, self._ov_w, self._ov_h = int(x), int(y), w, h
            user32.SetWindowPos(
                self._hwnd, HWND_TOPMOST, self._ov_x, self._ov_y, self._ov_w, self._ov_h,
                SWP_NOACTIVATE
            )

    def _handle_click(self, event: tk.Event) -> None:
        if self._on_left_click:
            self._on_left_click(int(event.x), int(event.y))

    def _handle_motion(self, event: tk.Event) -> None:
        self._mouse_pos = (int(event.x), int(event.y))
        if self._on_mouse_move:
            self._on_mouse_move(int(event.x), int(event.y))

    def _handle_wheel(self, event: tk.Event) -> None:
        if self._on_mouse_wheel:
            self._on_mouse_wheel(int(event.delta))

    def render_frame(
        self,
        table: Optional[TableGeometry],
        vision_res: Optional[VisionResult],
        sim: Optional[SimulationResult],
        calibration_step: int = 0,
        calib_pt1: Optional[Tuple[int, int]] = None,
        manual_mode: bool = False,
        manual_cue: Optional[Vec2] = None,
        show_balls: bool = True,
        show_table_box: bool = True,
        opportunities: Optional[list[ShotOpportunity]] = None,
    ) -> None:
        """Draws the current frame to an RGBA image and pushes it via UpdateLayeredWindow."""
        w, h = self._ov_w, self._ov_h
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img, "RGBA")
        pulse = 0.5 + 0.5 * math.sin(time.perf_counter() * 6.0)

        # 1. Calibration overlay (if active)
        if calibration_step > 0:
            draw.rectangle([0, 0, w - 1, h - 1], fill=(5, 10, 20, 95), outline=(0, 240, 255, 220), width=3)
            msg = (
                "CALIBRATION (1/2): Click TOP-LEFT inner cushion corner  |  ESC to cancel"
                if calibration_step == 1
                else "CALIBRATION (2/2): Click BOTTOM-RIGHT inner cushion corner  |  ESC to cancel"
            )
            self._draw_badge(draw, w // 2, 34, msg, bg=(12, 18, 30, 235), fg=(0, 245, 255, 255), font=self._font_lg)

            if calib_pt1 is not None:
                px, py = calib_pt1
                draw.ellipse([px - 6, py - 6, px + 6, py + 6], fill=(0, 255, 160, 255))
                if self._mouse_pos is not None:
                    mx, my = self._mouse_pos
                    draw.rectangle([min(px, mx), min(py, my), max(px, mx), max(py, my)],
                                   outline=(0, 255, 160, 220), width=2)
            if self._mouse_pos is not None:
                mx, my = self._mouse_pos
                draw.line([(mx, 0), (mx, h)], fill=(0, 240, 255, 130), width=1)
                draw.line([(0, my), (w, my)], fill=(0, 240, 255, 130), width=1)

            self._push_layered(img)
            return

        if table is None:
            self._draw_badge(
                draw, w // 2, 34,
                "No Table Calibrated — Click 'Auto-Detect' or press F1 to Calibrate",
                bg=(20, 14, 18, 220), fg=(255, 190, 60, 255), font=self._font_md
            )
            self._push_layered(img)
            return

        # Ball radius for every drawing below (must be defined before the
        # Shot Advisor block, which uses it to size the ghost-ball rings).
        r = table.ball_radius

        # 2. Table Inner Rail Box & 6 Pockets
        if show_table_box:
            l, t, r_x, b_y = table.left, table.top, table.right, table.bottom
            draw.rectangle([l, t, r_x, b_y], outline=(0, 220, 255, 95), width=2)
            # Corner L-brackets
            blen = 18
            for cx, cy, dx, dy in [
                (l, t, 1, 1), (r_x, t, -1, 1), (l, b_y, 1, -1), (r_x, b_y, -1, -1)
            ]:
                draw.line([(cx, cy), (cx + dx * blen, cy)], fill=(0, 245, 255, 210), width=3)
                draw.line([(cx, cy), (cx, cy + dy * blen)], fill=(0, 245, 255, 210), width=3)

        pocket_events_by_idx = {}
        if sim is not None:
            for pe in sim.pocket_events:
                pocket_events_by_idx[pe.pocket_index] = pe

        pockets = table.pockets()
        pr = table.pocket_radius
        for idx, p in enumerate(pockets):
            pe = pocket_events_by_idx.get(idx)
            if pe is not None:
                if pe.is_cue:
                    col = (255, 65, 85, int(180 + 75 * pulse))
                    label = "SCRATCH!"
                else:
                    col = (0, 255, 136, int(180 + 75 * pulse))
                    label = "POCKET!"
                ring_r = pr * (1.05 + 0.18 * pulse)
                draw.ellipse([p.x - ring_r, p.y - ring_r, p.x + ring_r, p.y + ring_r], outline=col, width=4)
                draw.ellipse([p.x - pr * 0.65, p.y - pr * 0.65, p.x + pr * 0.65, p.y + pr * 0.65],
                             fill=(col[0], col[1], col[2], 65), outline=col, width=2)
                self._draw_badge(draw, int(p.x), int(p.y - pr - 14), label,
                                 bg=(10, 14, 22, 220), fg=col, font=self._font_sm)
            elif show_table_box:
                draw.ellipse([p.x - pr, p.y - pr, p.x + pr, p.y + pr], outline=(255, 255, 255, 55), width=1)

        # 3. Shot Advisor Opportunities (All Makeable Balls & Probabilities)
        if opportunities:
            for opp in opportunities:
                p_col = (0, 255, 136, 150) if opp.probability >= 70 else (255, 200, 50, 135)
                self._draw_dashed_line(
                    draw, opp.ball_pos.tuple(), opp.pocket_pos.tuple(),
                    color=p_col, width=2, dash=5
                )
                draw.ellipse(
                    [opp.ghost_pos.x - r * 0.65, opp.ghost_pos.y - r * 0.65,
                     opp.ghost_pos.x + r * 0.65, opp.ghost_pos.y + r * 0.65],
                    outline=p_col, width=1
                )
                self._draw_badge(
                    draw, int(opp.ball_pos.x), int(opp.ball_pos.y - r - 12),
                    f"{opp.probability}%", bg=(10, 15, 24, 195), fg=p_col[:3] + (240,), font=self._font_sm
                )

        # 4. Detected Balls
        if show_balls and vision_res is not None:
            for b in vision_res.balls:
                bx, by = b.pos.x, b.pos.y
                draw.ellipse([bx - r, by - r, bx + r, by + r], outline=(255, 220, 90, 140), width=2)

            cue_p = manual_cue if manual_mode and manual_cue is not None else vision_res.cue_pos
            if cue_p is not None:
                draw.ellipse([cue_p.x - r - 2, cue_p.y - r - 2, cue_p.x + r + 2, cue_p.y + r + 2],
                             outline=(0, 245, 255, 220), width=2)

        # 4. Simulation Trajectories, Ghost Ball, & Stopping Positions (Color-Coded Pro Style)
        if sim is not None:
            pocketed_ids = {pe.ball_id for pe in sim.pocket_events if not pe.is_cue}

            # 4a. Object ball trajectories (each ball in its own color!)
            for bid, pts in sim.ball_paths.items():
                if len(pts) < 2:
                    continue
                is_pocketed = bid in pocketed_ids
                bc = sim.ball_colors.get(bid, (255, 200, 40))
                # If ball is very dark (8-ball), keep dark core with crisp white/gray outline
                is_dark = (bc[0] + bc[1] + bc[2]) < 150
                outline_col = (240, 240, 245, 190) if is_dark else (10, 14, 20, 175)
                core_col = (bc[0], bc[1], bc[2], 245)
                self._draw_glow_polyline(draw, pts, outline_col, core_col, glow_w=5, core_w=3)

                # Hollow ring at stopping position (never solid-filled so vision never sees it as a ball)
                if not is_pocketed and bid in sim.final_positions:
                    fx, fy = sim.final_positions[bid]
                    dot_r = max(5.0, r * 0.85)
                    draw.ellipse([fx - dot_r, fy - dot_r, fx + dot_r, fy + dot_r],
                                 outline=core_col, width=2)
                    self._draw_crosshair(draw, fx, fy, 4, core_col)

            # 4b. Cue ball trajectory (skip the initial cue->ghost segment in Auto-Vision so the game's white aim line stays 100% uncovered!)
            cue_pts = sim.cue_path
            if not manual_mode and sim.ghost_ball_pos is not None and len(cue_pts) >= 2:
                # Find the point closest to ghost_ball_pos and start drawing from there
                gx, gy = sim.ghost_ball_pos
                best_i = 0
                best_d = 1e18
                for i, (px, py) in enumerate(cue_pts):
                    d = (px - gx) ** 2 + (py - gy) ** 2
                    if d < best_d:
                        best_d = d
                        best_i = i
                cue_pts = cue_pts[best_i:]

            if len(cue_pts) >= 2:
                self._draw_glow_polyline(
                    draw, cue_pts,
                    glow_col=(10, 14, 22, 175),
                    core_col=(0, 235, 255, 245),
                    glow_w=5, core_w=3
                )

            # 4c. 90-degree Stun Tangent Line
            if sim.stun_tangent_line is not None:
                p1, p2 = sim.stun_tangent_line
                self._draw_dashed_line(draw, p1, p2, (200, 120, 255, 200), width=2, dash=6)

            # 4d. Ghost Ball at impact (Neon Cyan ring)
            if sim.ghost_ball_pos is not None:
                gx, gy = sim.ghost_ball_pos
                draw.ellipse([gx - r, gy - r, gx + r, gy + r],
                             fill=(0, 235, 255, 35), outline=(0, 235, 255, 240), width=2)

            # 4e. Cue Ball Stopping Position (Hollow Neon Cyan ring)
            if sim.cue_final_pos is not None and not sim.cue_pocketed:
                cx, cy = sim.cue_final_pos
                dot_r = max(5.0, r * 0.85)
                draw.ellipse([cx - dot_r, cy - dot_r, cx + dot_r, cy + dot_r],
                             outline=(0, 235, 255, 240), width=2)
                self._draw_crosshair(draw, cx, cy, 4, (0, 235, 255, 240))

        if manual_mode:
            self._draw_badge(
                draw, w // 2, int(table.top - 18) if table.top > 30 else 22,
                "MANUAL AIM MODE (F2 to return to Click-Through)  |  Move mouse to aim, Scroll for Power",
                bg=(14, 20, 32, 225), fg=(0, 245, 255, 255), font=self._font_sm
            )

        self._push_layered(img)

    @staticmethod
    def _draw_glow_polyline(
        draw: ImageDraw.ImageDraw,
        pts: list[Tuple[float, float]],
        glow_col: Tuple[int, int, int, int],
        core_col: Tuple[int, int, int, int],
        glow_w: int = 7,
        core_w: int = 2,
    ) -> None:
        if len(pts) < 2:
            return
        draw.line(pts, fill=glow_col, width=glow_w, joint="curve")
        draw.line(pts, fill=core_col, width=core_w, joint="curve")

    @staticmethod
    def _draw_dashed_line(
        draw: ImageDraw.ImageDraw,
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        color: Tuple[int, int, int, int],
        width: int = 2,
        dash: int = 6,
    ) -> None:
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        dist = math.hypot(dx, dy)
        if dist < 1.0:
            return
        steps = max(1, int(dist / (dash * 2)))
        for i in range(steps):
            t0 = (i * 2 * dash) / dist
            t1 = min(1.0, ((i * 2 + 1) * dash) / dist)
            sx = p1[0] + dx * t0
            sy = p1[1] + dy * t0
            ex = p1[0] + dx * t1
            ey = p1[1] + dy * t1
            draw.line([(sx, sy), (ex, ey)], fill=color, width=width)

    @staticmethod
    def _draw_crosshair(
        draw: ImageDraw.ImageDraw, x: float, y: float, size: int, color: Tuple[int, int, int, int]
    ) -> None:
        draw.line([(x - size, y), (x + size, y)], fill=color, width=2)
        draw.line([(x, y - size), (x, y + size)], fill=color, width=2)

    @staticmethod
    def _draw_badge(
        draw: ImageDraw.ImageDraw,
        cx: int,
        cy: int,
        text: str,
        bg: Tuple[int, int, int, int],
        fg: Tuple[int, int, int, int],
        font: ImageFont.ImageFont,
    ) -> None:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        pad_x, pad_y = 8, 4
        x1 = cx - tw // 2 - pad_x
        y1 = cy - th // 2 - pad_y
        x2 = cx + tw // 2 + pad_x
        y2 = cy + th // 2 + pad_y
        draw.rounded_rectangle([x1, y1, x2, y2], radius=6, fill=bg, outline=(fg[0], fg[1], fg[2], 140), width=1)
        draw.text((cx - tw // 2, cy - th // 2 - 1), text, fill=fg, font=font)

    def _push_layered(self, img: Image.Image) -> None:
        """Converts RGBA PIL Image to premultiplied BGRA DIB and calls UpdateLayeredWindow."""
        w, h = img.size
        rgba = np.asarray(img, dtype=np.uint8)
        bgra = rgba[:, :, [2, 1, 0, 3]].copy()
        alpha = bgra[:, :, 3:4].astype(np.float32) / 255.0
        bgra[:, :, :3] = (bgra[:, :, :3].astype(np.float32) * alpha).astype(np.uint8)

        hdc_screen = user32.GetDC(0)
        hdc_mem = gdi32.CreateCompatibleDC(hdc_screen)

        bmi = BITMAPINFOHEADER()
        bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.biWidth = w
        bmi.biHeight = -h
        bmi.biPlanes = 1
        bmi.biBitCount = 32
        bmi.biCompression = BI_RGB

        bits_ptr = ctypes.c_void_p()
        hbmp = gdi32.CreateDIBSection(
            hdc_mem, ctypes.byref(bmi), DIB_RGB_COLORS, ctypes.byref(bits_ptr), None, 0
        )
        if hbmp and bits_ptr.value:
            ctypes.memmove(bits_ptr.value, bgra.ctypes.data, w * h * 4)
            old_bmp = gdi32.SelectObject(hdc_mem, hbmp)

            pt_dst = POINT(self._ov_x, self._ov_y)
            sz = SIZE(w, h)
            pt_src = POINT(0, 0)
            blend = BLENDFUNCTION(AC_SRC_OVER, 0, 255, AC_SRC_ALPHA)

            user32.UpdateLayeredWindow(
                self._hwnd,
                hdc_screen,
                ctypes.byref(pt_dst),
                ctypes.byref(sz),
                hdc_mem,
                ctypes.byref(pt_src),
                0,
                ctypes.byref(blend),
                ULW_ALPHA,
            )
            gdi32.SelectObject(hdc_mem, old_bmp)

        if hbmp:
            gdi32.DeleteObject(hbmp)
        gdi32.DeleteDC(hdc_mem)
        user32.ReleaseDC(0, hdc_screen)
