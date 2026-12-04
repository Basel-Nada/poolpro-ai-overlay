"""
PoolPro Aim & Physics Overlay — Main Application & Floating Control HUD.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import threading
import time
import tkinter as tk
from dataclasses import asdict
from typing import Optional, Tuple

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

import customtkinter as ctk
import keyboard
import numpy as np

from overlay_canvas import LayeredOverlay
from physics import (
    Ball,
    ShotOpportunity,
    SimulationResult,
    TableGeometry,
    Vec2,
    compute_shot_opportunities,
    simulate_shot,
)
from vision import (
    FELT_MIN_COVERAGE,
    ScreenVision,
    VisionResult,
    felt_coverage,
    read_shot_power_source,
)
from window_tracker import WindowRect, find_game_window

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "poolpro.log")


def _log(message: str) -> None:
    """Append one line to poolpro.log. Launched with pythonw there is no
    console, so without this a crash leaves no trace at all."""
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n")
    except Exception:
        pass


def _log_exception(context: str) -> None:
    import traceback

    _log(f"ERROR in {context}:\n{traceback.format_exc()}")


class SpinPad(tk.Canvas):
    """Interactive circular cue-ball spin/english selector."""

    def __init__(self, master: tk.Misc, size: int = 76, on_change=None) -> None:
        super().__init__(master, width=size, height=size, bg="#141923", highlightthickness=0)
        self._size = size
        self._on_change = on_change
        self._sx = 0.0  # -1..1 (left/right english)
        self._sy = 0.0  # -1..1 (back/top spin: +1 = top, -1 = back)

        self.bind("<Button-1>", self._on_drag)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<Double-Button-1>", lambda _e: self.reset())
        self._redraw()

    def reset(self) -> None:
        self.set_spin(0.0, 0.0)
        if self._on_change:
            self._on_change(self._sx, self._sy)

    def set_spin(self, sx: float, sy: float) -> None:
        sx = max(-1.0, min(1.0, float(sx)))
        sy = max(-1.0, min(1.0, float(sy)))
        if abs(sx - self._sx) > 0.02 or abs(sy - self._sy) > 0.02:
            self._sx = sx
            self._sy = sy
            self._redraw()

    def _on_drag(self, event: tk.Event) -> None:
        c = self._size * 0.5
        r = self._size * 0.40
        dx = (event.x - c) / r
        dy = (c - event.y) / r  # up is +1 (topspin)
        mag = (dx * dx + dy * dy) ** 0.5
        if mag > 1.0:
            dx /= mag
            dy /= mag
        self._sx = max(-1.0, min(1.0, dx))
        self._sy = max(-1.0, min(1.0, dy))
        self._redraw()
        if self._on_change:
            self._on_change(self._sx, self._sy)

    def _redraw(self) -> None:
        self.delete("all")
        s = self._size
        pad = 6
        self.create_oval(pad, pad, s - pad, s - pad, fill="#EAEFF7", outline="#00E5FF", width=2)
        c = s * 0.5
        self.create_line(c, pad + 4, c, s - pad - 4, fill="#B0BCCF", dash=(2, 2))
        self.create_line(pad + 4, c, s - pad - 4, c, fill="#B0BCCF", dash=(2, 2))
        r = s * 0.40
        px = c + self._sx * r
        py = c - self._sy * r
        self.create_oval(px - 5, py - 5, px + 5, py + 5, fill="#FF3B5C", outline="#FFFFFF", width=1)


class PoolProApp:
    def __init__(self) -> None:
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")

        self.root = ctk.CTk()
        self.root.title("PoolPro Overlay HUD")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.configure(fg_color="#0E131D")
        self.root.geometry("290x485+24+90")

        # State
        self._vision = ScreenVision()
        self._table: Optional[TableGeometry] = None
        self._window_rect: Optional[WindowRect] = None
        self._last_vision: Optional[VisionResult] = None
        self._last_sim: Optional[SimulationResult] = None

        self._auto_vision = True
        self._manual_mode = False
        self._overlay_visible = True
        self._show_balls = False
        self._show_table_box = True
        self._show_advisor = False
        self._detected_power: Optional[float] = None
        self._detected_power_time = 0.0
        # Vision worker state (only the worker thread touches these)
        self._felt_ref_hue: Optional[int] = None
        self._last_fp: Optional[np.ndarray] = None
        self._good_vision: Optional[VisionResult] = None
        self._cue_miss = 0
        self._ball_drop = 0
        self._last_power_log = 0.0
        # Published to the render loop under _vision_lock
        self._vision_time = 0.0
        self._scene_ok = True
        self._sim_cache_key = None
        self._sim_cache: Optional[SimulationResult] = None
        self._last_win_size: Optional[Tuple[int, int]] = None
        self._smooth_aim: Optional[Vec2] = None

        self._power = 0.70
        self._spin_follow = 0.0
        self._spin_side = 0.0
        self._max_bounces = 4
        self._capture_excluded = True  # overlay hidden from screenshots (F6 toggles)

        # Calibration state
        self._calib_step = 0
        self._calib_pt1: Optional[Tuple[int, int]] = None

        # Manual aim state
        self._manual_cue: Optional[Vec2] = None
        self._manual_mouse: Optional[Vec2] = None

        # Debounced config saving
        self._config_save_id: Optional[str] = None

        # Thread-safe vision sharing
        self._vision_lock = threading.Lock()
        self._latest_frame_vision: Optional[VisionResult] = None
        self._running = True

        self._load_config()

        # Overlay window
        self.overlay = LayeredOverlay(
            self.root,
            on_left_click=self._on_overlay_click,
            on_mouse_move=self._on_overlay_move,
            on_mouse_wheel=self._on_overlay_wheel,
        )

        self.overlay.set_capture_excluded(self._capture_excluded)
        self._build_hud()
        self._register_hotkeys()

        # Background vision worker thread
        self._worker = threading.Thread(target=self._vision_loop, daemon=True)
        self._worker.start()

        # UI render loop (~30 FPS)
        self.root.after(30, self._tick)

    def _build_hud(self) -> None:
        outer = ctk.CTkFrame(
            self.root, fg_color="#0E131D", border_color="#1F3A52", border_width=1, corner_radius=12
        )
        outer.pack(fill="both", expand=True, padx=1, pady=1)

        # Draggable Header
        header = ctk.CTkFrame(outer, fg_color="#141C2B", corner_radius=10, height=36)
        header.pack(fill="x", padx=6, pady=(6, 4))
        header.pack_propagate(False)

        title_lbl = ctk.CTkLabel(
            header, text="POOLPRO AI", font=("Segoe UI", 13, "bold"), text_color="#00E5FF"
        )
        title_lbl.pack(side="left", padx=10)

        self._status_lbl = ctk.CTkLabel(
            header, text="Searching...", font=("Segoe UI", 10), text_color="#FFB800"
        )
        self._status_lbl.pack(side="left", padx=4)

        close_btn = ctk.CTkButton(
            header, text="✕", width=24, height=24, fg_color="transparent",
            hover_color="#3A1D28", text_color="#94A3B8", command=self.quit
        )
        close_btn.pack(side="right", padx=6)

        for widget in (header, title_lbl, self._status_lbl):
            widget.bind("<Button-1>", self._start_drag)
            widget.bind("<B1-Motion>", self._on_drag)

        # Calibration Row
        calib_row = ctk.CTkFrame(outer, fg_color="transparent")
        calib_row.pack(fill="x", padx=10, pady=(4, 2))

        ctk.CTkButton(
            calib_row, text="Auto-Detect", height=28, fg_color="#16324A",
            hover_color="#1E4769", font=("Segoe UI", 11, "bold"),
            command=self.auto_detect_table
        ).pack(side="left", fill="x", expand=True, padx=(0, 4))

        ctk.CTkButton(
            calib_row, text="Calibrate (F1)", height=28, fg_color="#1A2436",
            hover_color="#25334C", font=("Segoe UI", 11),
            command=self.start_calibration
        ).pack(side="left", fill="x", expand=True, padx=(4, 0))

        # Mode Switches
        mode_frame = ctk.CTkFrame(outer, fg_color="#131A27", corner_radius=8)
        mode_frame.pack(fill="x", padx=10, pady=6)

        self._var_auto = tk.BooleanVar(value=self._auto_vision)
        ctk.CTkSwitch(
            mode_frame, text="Auto-Vision (F3)", variable=self._var_auto,
            progress_color="#00D4FF", font=("Segoe UI", 11),
            command=self._on_toggle_auto
        ).pack(anchor="w", padx=10, pady=(6, 3))

        self._var_manual = tk.BooleanVar(value=self._manual_mode)
        ctk.CTkSwitch(
            mode_frame, text="Manual Aim Mode (F2)", variable=self._var_manual,
            progress_color="#00FF88", font=("Segoe UI", 11),
            command=self._on_toggle_manual
        ).pack(anchor="w", padx=10, pady=(3, 6))

        # Power Slider
        pwr_frame = ctk.CTkFrame(outer, fg_color="#131A27", corner_radius=8)
        pwr_frame.pack(fill="x", padx=10, pady=4)

        pwr_top = ctk.CTkFrame(pwr_frame, fg_color="transparent")
        pwr_top.pack(fill="x", padx=10, pady=(6, 0))
        ctk.CTkLabel(pwr_top, text="Shot Power (Stop Pred.)", font=("Segoe UI", 11), text_color="#CBD5E1").pack(side="left")
        self._pwr_lbl = ctk.CTkLabel(pwr_top, text=f"{int(self._power * 100)}%", font=("Segoe UI", 11, "bold"), text_color="#00E5FF")
        self._pwr_lbl.pack(side="right")

        self._pwr_slider = ctk.CTkSlider(
            pwr_frame, from_=0.10, to=1.0, number_of_steps=90,
            progress_color="#00D4FF", button_color="#00E5FF",
            command=self._on_power_change
        )
        self._pwr_slider.set(self._power)
        self._pwr_slider.pack(fill="x", padx=10, pady=(4, 8))

        # Spin Pad + Bounces
        mid_row = ctk.CTkFrame(outer, fg_color="#131A27", corner_radius=8)
        mid_row.pack(fill="x", padx=10, pady=4)

        spin_col = ctk.CTkFrame(mid_row, fg_color="transparent")
        spin_col.pack(side="left", padx=10, pady=6)
        ctk.CTkLabel(spin_col, text="Spin / English", font=("Segoe UI", 10), text_color="#94A3B8").pack()
        self._spin_pad = SpinPad(spin_col, size=74, on_change=self._on_spin_change)
        self._spin_pad.pack(pady=3)
        ctk.CTkButton(
            spin_col, text="Reset", width=56, height=20, font=("Segoe UI", 10),
            fg_color="#1E293B", hover_color="#334155", command=self._spin_pad.reset
        ).pack()

        bounce_col = ctk.CTkFrame(mid_row, fg_color="transparent")
        bounce_col.pack(side="right", fill="both", expand=True, padx=(0, 10), pady=6)
        ctk.CTkLabel(bounce_col, text="Rail Bounces", font=("Segoe UI", 10), text_color="#94A3B8").pack(anchor="w")

        self._bounce_seg = ctk.CTkSegmentedButton(
            bounce_col, values=["1", "2", "3", "4", "5"],
            selected_color="#00B8D4", command=self._on_bounce_change
        )
        self._bounce_seg.set(str(self._max_bounces))
        self._bounce_seg.pack(fill="x", pady=(4, 8))

        self._var_balls = tk.BooleanVar(value=self._show_balls)
        ctk.CTkCheckBox(
            bounce_col, text="Show Ball Rings", variable=self._var_balls,
            font=("Segoe UI", 10), checkbox_width=16, checkbox_height=16,
            command=lambda: setattr(self, "_show_balls", self._var_balls.get())
        ).pack(anchor="w", pady=2)

        self._var_box = tk.BooleanVar(value=self._show_table_box)
        ctk.CTkCheckBox(
            bounce_col, text="Show Table Box", variable=self._var_box,
            font=("Segoe UI", 10), checkbox_width=16, checkbox_height=16,
            command=lambda: setattr(self, "_show_table_box", self._var_box.get())
        ).pack(anchor="w", pady=2)

        self._var_advisor = tk.BooleanVar(value=self._show_advisor)
        ctk.CTkCheckBox(
            bounce_col, text="Shot Advisor (%)", variable=self._var_advisor,
            font=("Segoe UI", 10), checkbox_width=16, checkbox_height=16,
            command=lambda: setattr(self, "_show_advisor", self._var_advisor.get())
        ).pack(anchor="w", pady=2)

        # Footer Hotkeys
        self._capture_lbl = ctk.CTkLabel(outer, text="", font=("Segoe UI", 9, "bold"))
        self._capture_lbl.pack(side="bottom", pady=(0, 0))
        self._refresh_capture_label()
        footer = ctk.CTkLabel(
            outer,
            text="F1: Calibrate | F2: Manual | F3: Vision | F4: Hide | F6: Capture",
            font=("Segoe UI", 9), text_color="#64748B"
        )
        footer.pack(side="bottom", pady=(2, 8))

    def _start_drag(self, event: tk.Event) -> None:
        self._drag_x = event.x
        self._drag_y = event.y

    def _on_drag(self, event: tk.Event) -> None:
        nx = self.root.winfo_x() + (event.x - self._drag_x)
        ny = self.root.winfo_y() + (event.y - self._drag_y)
        self.root.geometry(f"+{nx}+{ny}")

    def _register_hotkeys(self) -> None:
        try:
            keyboard.add_hotkey("f1", lambda: self.root.after(0, self.start_calibration))
            keyboard.add_hotkey("f2", lambda: self.root.after(0, self.toggle_manual_mode))
            keyboard.add_hotkey("f3", lambda: self.root.after(0, self.toggle_auto_vision))
            keyboard.add_hotkey("f4", lambda: self.root.after(0, self.toggle_overlay_visible))
            keyboard.add_hotkey("f6", lambda: self.root.after(0, self.toggle_capture_excluded))
            keyboard.add_hotkey("esc", lambda: self.root.after(0, self.cancel_calibration))
        except Exception:
            pass

    def _on_power_change(self, val: float) -> None:
        self._power = float(val)
        self._pwr_lbl.configure(text=f"{int(self._power * 100)}%")
        self._schedule_config_save()

    def _schedule_config_save(self) -> None:
        """Debounce config writes. The slider fires on every pixel of a drag,
        which meant a disk write per event."""
        if self._config_save_id is not None:
            try:
                self.root.after_cancel(self._config_save_id)
            except Exception:
                pass
        self._config_save_id = self.root.after(600, self._save_config_now)

    def _save_config_now(self) -> None:
        self._config_save_id = None
        self._save_config()

    def _on_spin_change(self, sx: float, sy: float) -> None:
        self._spin_side = sx
        self._spin_follow = sy

    def _on_bounce_change(self, val: str) -> None:
        self._max_bounces = int(val)
        self._save_config()

    def _on_toggle_auto(self) -> None:
        self._auto_vision = self._var_auto.get()

    def _on_toggle_manual(self) -> None:
        self._manual_mode = self._var_manual.get()
        self._sync_click_through()

    def toggle_auto_vision(self) -> None:
        self._auto_vision = not self._auto_vision
        self._var_auto.set(self._auto_vision)

    def toggle_manual_mode(self) -> None:
        self._manual_mode = not self._manual_mode
        self._var_manual.set(self._manual_mode)
        self._sync_click_through()

    def _refresh_capture_label(self) -> None:
        try:
            if self._capture_excluded:
                self._capture_lbl.configure(text="F6 Capture: HIDDEN (screenshots won't show overlay)", text_color="#64748B")
            else:
                self._capture_lbl.configure(text="F6 Capture: VISIBLE (screenshots show overlay)", text_color="#FFB800")
        except Exception:
            pass

    def toggle_capture_excluded(self) -> None:
        """F6: let screenshots see the overlay (False) or hide it from them (True)."""
        self._capture_excluded = not self._capture_excluded
        self.overlay.set_capture_excluded(self._capture_excluded)
        self._refresh_capture_label()
        self._save_config()

    def toggle_overlay_visible(self) -> None:
        self._overlay_visible = not self._overlay_visible
        if self._overlay_visible:
            self.overlay.deiconify()
        else:
            self.overlay.withdraw()

    def _sync_click_through(self) -> None:
        interactive = (self._calib_step > 0) or self._manual_mode
        self.overlay.set_click_through(not interactive)

    def start_calibration(self) -> None:
        self._calib_step = 1
        self._calib_pt1 = None
        if not self._overlay_visible:
            self.toggle_overlay_visible()
        self._sync_click_through()

    def cancel_calibration(self) -> None:
        if self._calib_step > 0:
            self._calib_step = 0
            self._calib_pt1 = None
            self._sync_click_through()

    def auto_detect_table(self) -> None:
        ox, oy, ow, oh = self._get_overlay_bounds()
        img = self._vision.capture_region(ox, oy, ow, oh)
        if img is None:
            return
        detected = self._vision.auto_detect_table(img)
        if detected is not None:
            self._table = detected
            self._last_win_size = (ow, oh)
            self._save_config()
            self._status_lbl.configure(text="Table Locked", text_color="#00FF88")

    def _on_overlay_click(self, x: int, y: int) -> None:
        if self._calib_step == 1:
            self._calib_pt1 = (x, y)
            self._calib_step = 2
            return
        if self._calib_step == 2 and self._calib_pt1 is not None:
            x1, y1 = self._calib_pt1
            left, right = float(min(x1, x)), float(max(x1, x))
            top, bottom = float(min(y1, y)), float(max(y1, y))
            bw = max(50.0, right - left)
            ball_r = max(7.0, bw / 60.0)
            self._table = TableGeometry(
                left=left, top=top, right=right, bottom=bottom,
                ball_radius=ball_r, pocket_radius=ball_r * 1.72
            )
            self._calib_step = 0
            self._calib_pt1 = None
            self._sync_click_through()
            self._save_config()
            return

        if self._manual_mode:
            self._manual_cue = Vec2(float(x), float(y))

    def _on_overlay_move(self, x: int, y: int) -> None:
        if self._manual_mode:
            self._manual_mouse = Vec2(float(x), float(y))

    def _on_overlay_wheel(self, delta: int) -> None:
        if self._manual_mode:
            step = 0.05 if delta > 0 else -0.05
            self._power = max(0.10, min(1.0, self._power + step))
            self._pwr_slider.set(self._power)
            self._pwr_lbl.configure(text=f"{int(self._power * 100)}%")

    def _fresh_detected_power(self) -> Optional[float]:
        """The power read from the game gauge, if it is recent enough to trust.

        Manual aim mode keeps the slider: the player is planning there, not
        pulling a cue. Auto-vision also keeps the slider until the cue is
        actually being pulled, so aiming shows the planned trajectory instead
        of collapsing to a zero-power dot.
        """
        if not self._auto_vision or self._manual_mode or self._detected_power is None:
            return None
        if (time.perf_counter() - self._detected_power_time) > 0.5:
            return None
        if self._detected_power < 0.03:
            return None
        return self._detected_power

    def _get_overlay_bounds(self) -> Tuple[int, int, int, int]:
        if self._window_rect is not None:
            wr = self._window_rect
            return wr.left, wr.top, wr.width, wr.height
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        return 0, 0, sw, sh

    def _vision_loop(self) -> None:
        while self._running:
            try:
                self._vision_loop_inner()
            except Exception:
                _log_exception("_vision_loop")
                time.sleep(0.25)

    def _vision_loop_inner(self) -> None:
        last_win_check = 0.0
        while self._running:
            now = time.perf_counter()
            if now - last_win_check >= 0.8:
                wr = find_game_window()
                self._window_rect = wr
                last_win_check = now
                if wr is not None:
                    cur_sz = (wr.width, wr.height)
                    need_auto = self._table is None or (
                        self._last_win_size is not None and
                        (abs(cur_sz[0] - self._last_win_size[0]) > 15 or
                         abs(cur_sz[1] - self._last_win_size[1]) > 15)
                    )
                    if need_auto and self._calib_step == 0:
                        img = self._vision.capture_region(wr.left, wr.top, wr.width, wr.height)
                        if img is not None:
                            detected = self._vision.auto_detect_table(img)
                            if detected is not None:
                                self._table = detected
                                self._felt_ref_hue = None
                                self._good_vision = None
                                self._last_win_size = cur_sz
                                self._save_config()

            if self._auto_vision and self._table is not None and self._calib_step == 0:
                ox, oy, ow, oh = self._get_overlay_bounds()
                img = self._vision.capture_region(ox, oy, ow, oh)
                if img is not None:
                    self._process_frame(img)
                time.sleep(0.02)
            else:
                time.sleep(0.10)

    def _process_frame(self, img: np.ndarray) -> None:
        """Analyse one captured frame and publish the result for the render loop.

        The table is detected once (and again only when the window size changes);
        here we only read balls, power and spin. An identical frame is not
        analysed again, and a worse reading never replaces a good one for a frame
        or two, so the overlay does not flicker.
        """
        table = self._table
        now = time.perf_counter()
        fp = img[::8, ::8].astype(np.int16)
        if (
            self._last_fp is not None
            and fp.shape == self._last_fp.shape
            and float(np.abs(fp - self._last_fp).mean()) < 0.35
        ):
            # Nothing moved: keep the published result alive and fresh.
            with self._vision_lock:
                self._vision_time = now
                if self._detected_power is not None:
                    self._detected_power_time = now
            return
        self._last_fp = fp

        cov, ref = felt_coverage(img, table, self._felt_ref_hue)
        scene_ok = cov >= FELT_MIN_COVERAGE
        res: Optional[VisionResult] = None
        power: Optional[float] = None
        src = "none"
        if scene_ok:
            res = self._vision.analyze_table(img, table)
            if self._felt_ref_hue is None and ref is not None and res.cue_pos is not None:
                self._felt_ref_hue = ref
            # The game's own gauge (desktop app) or the cue-stick pull (web build).
            power, src = read_shot_power_source(img, table, res.cue_pos, res.aim_dir)
        published = self._merge_vision(res)

        with self._vision_lock:
            self._latest_frame_vision = published
            self._scene_ok = scene_ok
            self._vision_time = now
            if power is not None:
                self._detected_power = power
                self._detected_power_time = now
            elif not scene_ok:
                self._detected_power = None
        if now - self._last_power_log > 2.0:
            self._last_power_log = now
            _log(
                f"vision: scene_ok={scene_ok} felt={cov:.2f} cue={'y' if published and published.cue_pos else 'n'} "
                f"balls={len(published.balls) if published else 0} power={'none' if power is None else f'{power:.2f}'} src={src}"
            )

    def _merge_vision(self, res: Optional[VisionResult]) -> Optional[VisionResult]:
        """Fold a new detection into the last good one.

        - A frame with no cue ball keeps the last cue position for ~8 frames, then
          gives up, so a potted cue ball stops being drawn instead of lingering.
        - A frame that finds fewer balls than before is only believed after 4 in a
          row (a ball can really be potted), so a partial frame does not replace
          a good one.
        - Ball and cue positions that moved by less than a couple of pixels keep
          their old values, so the overlay does not shimmer.
        """
        if res is None:
            self._good_vision = None
            self._cue_miss = 0
            self._ball_drop = 0
            return None
        good = self._good_vision
        cue = res.cue_pos
        if cue is None:
            self._cue_miss += 1
            if good is not None and good.cue_pos is not None and self._cue_miss <= 8:
                cue = good.cue_pos
        else:
            self._cue_miss = 0
            if good is not None and good.cue_pos is not None and \
                    math.hypot(cue.x - good.cue_pos.x, cue.y - good.cue_pos.y) < 1.5:
                cue = good.cue_pos

        balls = res.balls
        if len(balls) > 15 and good is not None:
            balls = good.balls  # more balls than a table holds: a bad frame
        elif good is not None:
            if len(balls) < len(good.balls):
                self._ball_drop += 1
                if self._ball_drop < 4:
                    balls = good.balls
                else:
                    self._ball_drop = 0
            else:
                self._ball_drop = 0
                if len(balls) == len(good.balls) and self._same_balls(balls, good.balls):
                    balls = good.balls

        merged = VisionResult(
            cue_pos=cue,
            aim_dir=res.aim_dir,
            balls=balls,
            confidence=res.confidence,
            spin_side=res.spin_side,
            spin_follow=res.spin_follow,
        )
        if cue is not None:
            self._good_vision = merged
        return merged

    @staticmethod
    def _same_balls(a, b, tol: float = 2.5) -> bool:
        left = list(b)
        for ball in a:
            hit = None
            for other in left:
                if math.hypot(ball.pos.x - other.pos.x, ball.pos.y - other.pos.y) <= tol:
                    hit = other
                    break
            if hit is None:
                return False
            left.remove(hit)
        return True

    def _tick(self) -> None:
        if not self._running:
            return
        try:
            self._render_tick()
        except Exception:
            # One bad frame must never stop the render loop. Without this the
            # overlay froze permanently and the app looked dead while still
            # running (and silent, because run.bat launches pythonw).
            _log_exception("_tick")
        finally:
            if self._running:
                self.root.after(45, self._tick)

    def _render_tick(self) -> None:
        # Keep overlay aligned to game window
        ox, oy, ow, oh = self._get_overlay_bounds()
        self.overlay.set_bounds(ox, oy, ow, oh)

        if self._window_rect is not None:
            self._status_lbl.configure(text="8 Ball Pool", text_color="#00FF88")
        else:
            self._status_lbl.configure(text="Screen Mode", text_color="#FFB800")

        with self._vision_lock:
            vres = self._latest_frame_vision
            vtime = self._vision_time
            scene_ok = self._scene_ok

        now = time.perf_counter()
        # Draw nothing rather than a prediction from a remembered position: when
        # the frame is a menu or shop, the reading is stale, or the cue ball is gone
        # (potted), the overlay stays blank.
        suppress = False
        if self._auto_vision and self._table is not None and self._calib_step == 0:
            if (
                vres is None
                or not scene_ok
                or (now - vtime) > 0.6
                or vres.cue_pos is None
            ):
                suppress = True
                vres = None
                self._smooth_aim = None

        if vres is not None and vres.cue_pos is not None and vres.aim_dir is not None:
            # Only smooth tiny <= 0.6 deg jitter; snap instantly on real mouse movement
            if self._smooth_aim is not None and self._smooth_aim.dot(vres.aim_dir) > 0.99994:
                blended = self._smooth_aim * 0.30 + vres.aim_dir * 0.70
                self._smooth_aim = blended.normalized()
            else:
                self._smooth_aim = vres.aim_dir
            vres = VisionResult(
                cue_pos=vres.cue_pos,
                aim_dir=self._smooth_aim,
                balls=vres.balls,
                confidence=vres.confidence,
                spin_side=vres.spin_side,
                spin_follow=vres.spin_follow,
            )

        if self._auto_vision and vres is not None and vres.spin_side is not None and vres.spin_follow is not None:
            self._spin_side = vres.spin_side
            self._spin_follow = vres.spin_follow
            self._spin_pad.set_spin(self._spin_side, self._spin_follow)

        power_for_sim = self._power
        detected = self._fresh_detected_power()
        if detected is not None:
            power_for_sim = detected
        label = f"{int(power_for_sim * 100)}% (game)" if detected is not None else f"{int(self._power * 100)}%"
        try:
            if self._pwr_lbl.cget("text") != label:
                self._pwr_lbl.configure(text=label)
        except Exception:
            pass

        sim: Optional[SimulationResult] = None
        opportunities: Optional[list[ShotOpportunity]] = None
        if self._table is not None and self._calib_step == 0:
            balls = vres.balls if vres is not None else []
            cue_for_adv = self._manual_cue if self._manual_mode else (vres.cue_pos if vres else None)
            if self._show_advisor and cue_for_adv is not None and balls:
                opportunities = compute_shot_opportunities(self._table, cue_for_adv, balls, max_results=5)

            if self._manual_mode:
                cue_p = self._manual_cue or (vres.cue_pos if vres else None)
                if cue_p is None:
                    cue_p = Vec2(
                        (self._table.left + self._table.right) * 0.35,
                        (self._table.top + self._table.bottom) * 0.5,
                    )
                    self._manual_cue = cue_p
                aim_target = self._manual_mouse or Vec2(cue_p.x + 120.0, cue_p.y)
                aim_dir = aim_target - cue_p
                if aim_dir.length() > 3.0:
                    sim = self._simulate(cue_p, aim_dir, balls, power_for_sim)
            elif self._auto_vision and vres is not None and vres.cue_pos is not None and vres.aim_dir is not None:
                sim = self._simulate(vres.cue_pos, vres.aim_dir, balls, power_for_sim)

        if self._overlay_visible:
            self.overlay.render_frame(
                table=self._table,
                vision_res=vres,
                sim=sim,
                calibration_step=self._calib_step,
                calib_pt1=self._calib_pt1,
                manual_mode=self._manual_mode,
                manual_cue=self._manual_cue,
                show_balls=self._show_balls,
                show_table_box=self._show_table_box,
                opportunities=opportunities,
                suppress=suppress,
            )

    def _simulate(self, cue: Vec2, aim: Vec2, balls, power: float) -> SimulationResult:
        """simulate_shot, reusing the last result while its inputs are unchanged."""
        key = (
            id(self._table), round(cue.x, 1), round(cue.y, 1), round(aim.x, 3), round(aim.y, 3),
            round(power, 3), round(self._spin_follow, 2), round(self._spin_side, 2), self._max_bounces,
            tuple((round(b.pos.x, 1), round(b.pos.y, 1)) for b in balls),
        )
        if key == self._sim_cache_key and self._sim_cache is not None:
            return self._sim_cache
        sim = simulate_shot(
            self._table, cue, aim, balls,
            power=power,
            spin_follow=self._spin_follow,
            spin_side=self._spin_side,
            max_rail_bounces=self._max_bounces,
        )
        self._sim_cache_key = key
        self._sim_cache = sim
        return sim

    def _load_config(self) -> None:
        if not os.path.exists(CONFIG_PATH):
            return
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if "table" in data and data["table"]:
                self._table = TableGeometry(**data["table"])
            if "win_size" in data and data["win_size"]:
                self._last_win_size = (int(data["win_size"][0]), int(data["win_size"][1]))
            self._power = float(data.get("power", self._power))
            self._max_bounces = int(data.get("max_bounces", self._max_bounces))
            self._capture_excluded = bool(data.get("capture_excluded", True))
        except Exception:
            pass

    def _save_config(self) -> None:
        try:
            data = {
                "table": asdict(self._table) if self._table else None,
                "win_size": list(self._last_win_size) if self._last_win_size else None,
                "power": self._power,
                "max_bounces": self._max_bounces,
                "capture_excluded": self._capture_excluded,
            }
            with open(CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except Exception:
            pass

    def quit(self) -> None:
        self._running = False
        try:
            keyboard.unhook_all()
        except Exception:
            pass
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


if __name__ == "__main__":
    app = PoolProApp()
    app.run()
