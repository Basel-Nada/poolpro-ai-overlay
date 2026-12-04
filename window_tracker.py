"""
Win32 Window Tracking & Click-Through Overlay Helpers.
Tracks the target game window ("8 Ball Pool") and manages WS_EX_TRANSPARENT.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Optional

import pygetwindow as gw

user32 = ctypes.windll.user32
GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020


@dataclass
class WindowRect:
    left: int
    top: int
    width: int
    height: int
    title: str


def find_game_window(keywords: tuple[str, ...] = ("8 Ball Pool", "Pool", "Miniclip")) -> Optional[WindowRect]:
    """Finds the best matching visible game window."""
    try:
        windows = gw.getAllWindows()
    except Exception:
        return None

    for kw in keywords:
        kw_low = kw.lower()
        for w in windows:
            title = (w.title or "").strip()
            if not title:
                continue
            if kw_low in title.lower():
                if w.width > 300 and w.height > 200 and not w.isMinimized:
                    return WindowRect(
                        left=int(w.left),
                        top=int(w.top),
                        width=int(w.width),
                        height=int(w.height),
                        title=title,
                    )
    return None


def set_click_through(hwnd: int, enabled: bool) -> None:
    """Enables or disables WS_EX_TRANSPARENT on a Win32 window handle."""
    if not hwnd:
        return
    try:
        style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        if enabled:
            style |= WS_EX_LAYERED | WS_EX_TRANSPARENT
        else:
            style &= ~WS_EX_TRANSPARENT
        user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)
    except Exception:
        pass
