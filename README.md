# PoolPro AI Overlay

A real-time, click-through 2D physics & computer-vision aiming overlay for **8 Ball Pool** on Windows.

## Features
- **Auto-Vision (`F3`)**: Real-time screen capture via Win32 `BitBlt` + NumPy/SciPy to detect the table felt, cue ball, object balls, aiming guideline (`0.1°` precision), and top-right Spin/English icon.
- **2D Billiards Physics Engine**: Simulates elastic ball-ball collisions (including chain reactions), multi-rail cushion bounces (1–5 rails), spin/english deflection, rolling friction stopping positions, and 6-pocket capture detection (`POCKET!` / `SCRATCH!`).
- **Color-Coded Per-Pixel Alpha Overlay**: Smooth, non-blocking `UpdateLayeredWindow` (`WS_EX_TRANSPARENT`) overlay that tracks the game window automatically and draws each ball's path in its own color along with Ghost Ball and stopping-position rings.
- **Manual Aim Mode (`F2`) & Shot Advisor**: Interactive planning mode with scroll-wheel power control and optional all-ball pocket probability advisor.

## Quick Start
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Open **8 Ball Pool**, then run:
   ```bash
   python main.py
   ```
   *(Or double-click `run.bat` to launch without a console window.)*

## Hotkeys
- `F1`: 2-Point Manual Table Calibration
- `F2`: Toggle Manual Aim / Click-Through Mode
- `F3`: Toggle Auto-Vision On/Off
- `F4`: Show/Hide Overlay
- `ESC`: Cancel Calibration
