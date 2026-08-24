# -*- coding: utf-8 -*-
"""
采集 person_model 数据集的屏幕截图。

用法：
    python collect_person_model_dataset.py --preview
    python collect_person_model_dataset.py

运行前：
    1. 打开 SmartCar_VR。
    2. 打开 OpenMV IDE，并保持帧缓冲区面板可见。
    3. 如有需要，安装依赖：
       python -m pip install pillow pyautogui

将鼠标移到屏幕左上角即可安全中止 pyautogui。
"""

from __future__ import annotations

import argparse
import ctypes
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

try:
    import pyautogui
    from PIL import ImageGrab
except ImportError as exc:
    print("Missing dependency:", exc)
    print("Please run: python -m pip install pillow pyautogui")
    raise SystemExit(1)


OUTPUT_DIR = Path(r"D:\BaiduNetdiskDownload\person_model")

# 默认坐标使用屏幕绝对坐标。
# 如果希望使用相对窗口的坐标，请运行：
#     --load-button-mode window --crop-mode window
SMARTCAR_LOAD_BUTTON_XY = (1699, 515)
OPENMV_FRAME_CROP = (287, 139, 189, 419)  # x, y, width, height
SMARTCAR_LOAD_BUTTON_MODE = "screen"
OPENMV_FRAME_CROP_MODE = "screen"

DEFAULT_TARGET_COUNT = 1000
DEFAULT_AFTER_CLICK_DELAY = 0.5
DEFAULT_AFTER_FOCUS_DELAY = 0.25
DEFAULT_NAME_FORMAT = "{index:04d}.png"
DEFAULT_START_INDEX = 6000
VK_ESCAPE = 0x1B


user32 = ctypes.windll.user32


@dataclass(frozen=True)
class Rect:
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top


@dataclass(frozen=True)
class Window:
    hwnd: int
    title: str
    rect: Rect


class RECT(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_long),
        ("top", ctypes.c_long),
        ("right", ctypes.c_long),
        ("bottom", ctypes.c_long),
    ]


def enable_dpi_awareness() -> None:
    """让 Windows 坐标更可靠地匹配截图像素。"""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass


def enum_windows() -> Iterable[Window]:
    windows: list[Window] = []

    enum_proc_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

    def callback(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True

        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True

        buffer = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buffer, length + 1)
        title = buffer.value.strip()
        if not title:
            return True

        rect = get_window_rect(hwnd)
        if rect.width > 0 and rect.height > 0:
            windows.append(Window(hwnd=hwnd, title=title, rect=rect))
        return True

    user32.EnumWindows(enum_proc_type(callback), 0)
    return windows


def get_window_rect(hwnd: int) -> Rect:
    rect = RECT()

# DWM 可用时优先使用可见窗口边界。
    try:
        dwmapi = ctypes.windll.dwmapi
        result = dwmapi.DwmGetWindowAttribute(
            ctypes.c_void_p(hwnd),
            ctypes.c_uint(9),  # DWMWA_EXTENDED_FRAME_BOUNDS
            ctypes.byref(rect),
            ctypes.sizeof(rect),
        )
        if result == 0:
            return Rect(rect.left, rect.top, rect.right, rect.bottom)
    except Exception:
        pass

    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    return Rect(rect.left, rect.top, rect.right, rect.bottom)


def find_window(title_part: str) -> Window:
    title_part_lower = title_part.lower()
    matches = [
        window
        for window in enum_windows()
        if title_part_lower in window.title.lower()
    ]

    if not matches:
        visible = "\n".join(f"  - {window.title}" for window in enum_windows())
        raise RuntimeError(
            f"Cannot find a visible window containing title: {title_part!r}\n"
            f"Visible windows:\n{visible}"
        )

# 选择最大的匹配窗口，避免误选打开的小对话框。
    return max(matches, key=lambda window: window.rect.width * window.rect.height)


def focus_window(window: Window, delay: float, restore: bool = False) -> Window:
    if restore:
        user32.ShowWindow(window.hwnd, 9)  # SW_RESTORE
    user32.SetForegroundWindow(window.hwnd)
    time.sleep(delay)
    return Window(window.hwnd, window.title, get_window_rect(window.hwnd))


def point_in_rect(x: int, y: int, rect: Rect) -> bool:
    return rect.left <= x <= rect.right and rect.top <= y <= rect.bottom


def resolve_point(window: Window, xy: tuple[int, int], mode: str) -> tuple[int, int]:
    if mode == "screen":
        return xy
    if mode == "window":
        return window.rect.left + xy[0], window.rect.top + xy[1]
    raise ValueError(f"Unknown point coordinate mode: {mode!r}")


def resolve_crop(
    window: Window,
    crop: tuple[int, int, int, int],
    mode: str,
) -> tuple[int, int, int, int]:
    x, y, width, height = crop
    if mode == "screen":
        return x, y, width, height
    if mode == "window":
        return window.rect.left + x, window.rect.top + y, width, height
    raise ValueError(f"Unknown crop coordinate mode: {mode!r}")


def click_load_button(window: Window, xy: tuple[int, int], mode: str) -> None:
    x, y = resolve_point(window, xy, mode)
    print(
        f"Click load map at screen ({x}, {y}); "
        f"{mode} coords={xy}; SmartCar rect={window.rect}"
    )
    if not point_in_rect(x, y, window.rect):
        print("Warning: click point is outside the SmartCar_VR window.")
    pyautogui.moveTo(x=x, y=y, duration=0.05)
    pyautogui.click(x=x, y=y)


def crop_frame(window: Window, crop: tuple[int, int, int, int], mode: str):
    left, top, width, height = resolve_crop(window, crop, mode)
    return ImageGrab.grab(bbox=(left, top, left + width, top + height))


def esc_pressed() -> bool:
    return bool(user32.GetAsyncKeyState(VK_ESCAPE) & 0x8000)


def wait_with_escape(seconds: float, interval: float = 0.03) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if esc_pressed():
            return True
        time.sleep(min(interval, max(0.0, deadline - time.time())))
    return False


def filename_for_index(name_format: str, prefix: str, index: int) -> str:
    return name_format.format(index=index, prefix=prefix)


def existing_image_numbers(output_dir: Path, prefix: str, name_format: str) -> list[int]:
    if name_format == "{index:04d}.png":
        pattern = re.compile(r"^(\d+)\.png$", re.IGNORECASE)
    elif name_format == "{prefix}_{index:04d}.png":
        pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)\.png$", re.IGNORECASE)
    else:
        sample = re.escape(filename_for_index(name_format, prefix, 123456))
        pattern_text = sample.replace("123456", r"(\d+)")
        pattern = re.compile(rf"^{pattern_text}$", re.IGNORECASE)

    numbers: list[int] = []
    if not output_dir.exists():
        return numbers

    for path in output_dir.iterdir():
        match = pattern.match(path.name)
        if match:
            numbers.append(int(match.group(1)))
    return sorted(numbers)


def save_preview(args: argparse.Namespace) -> None:
    smartcar = focus_window(
        find_window(args.smartcar_title),
        args.after_focus_delay,
        restore=args.restore_windows,
    )
    click_load_button(smartcar, args.load_button, args.load_button_mode)
    time.sleep(args.after_click_delay)

    openmv = focus_window(
        find_window(args.openmv_title),
        args.after_focus_delay,
        restore=args.restore_windows,
    )
    image = crop_frame(openmv, args.crop, args.crop_mode)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    preview_path = OUTPUT_DIR / "preview.png"
    image.save(preview_path)
    print(f"Preview saved: {preview_path}")
    print(f"OpenMV window: {openmv.title!r}, rect={openmv.rect}")
    print(f"Crop relative to OpenMV: {args.crop}")


def collect(args: argparse.Namespace) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    existing_numbers = existing_image_numbers(OUTPUT_DIR, args.prefix, args.name_format)
    saved_count = len(existing_numbers)
    if saved_count >= args.target:
        print(f"Already have {saved_count} images in {OUTPUT_DIR}; target is {args.target}.")
        return

    next_number = max(args.start_index, max(existing_numbers) + 1) if existing_numbers else args.start_index
    remaining = args.target - saved_count

    print(f"Output: {OUTPUT_DIR}")
    print(f"Existing images: {saved_count}")
    print(f"Need to capture: {remaining}")
    print("Starting in 3 seconds. Press ESC to stop.")
    if wait_with_escape(3):
        print("Stopped before start: ESC pressed.")
        return

    smartcar = find_window(args.smartcar_title)
    openmv = find_window(args.openmv_title)

    for index in range(next_number, next_number + remaining):
        if esc_pressed():
            print("Stopped: ESC pressed.")
            break

        smartcar = focus_window(
            smartcar,
            args.after_focus_delay,
            restore=args.restore_windows,
        )
        click_load_button(smartcar, args.load_button, args.load_button_mode)
        if wait_with_escape(args.after_click_delay):
            print("Stopped: ESC pressed.")
            break

        openmv = focus_window(
            openmv,
            args.after_focus_delay,
            restore=args.restore_windows,
        )
        image = crop_frame(openmv, args.crop, args.crop_mode)
        path = OUTPUT_DIR / filename_for_index(args.name_format, args.prefix, index)
        image.save(path)

        captured = index - next_number + 1
        print(f"[{captured:03d}/{remaining:03d}] saved {path.name}")

    print("Done.")


def parse_xy(value: str) -> tuple[int, int]:
    parts = value.split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("Expected format: x,y")
    return int(parts[0]), int(parts[1])


def parse_crop(value: str) -> tuple[int, int, int, int]:
    parts = value.split(",")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("Expected format: x,y,width,height")
    return tuple(int(part) for part in parts)  # type: ignore[return-value]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect 600 OpenMV framebuffer screenshots.")
    parser.add_argument("--preview", action="store_true", help="Only save one preview crop.")
    parser.add_argument("--target", type=int, default=DEFAULT_TARGET_COUNT, help="Target total image count.")
    parser.add_argument("--prefix", default="person", help="Saved file prefix.")
    parser.add_argument("--name-format", default=DEFAULT_NAME_FORMAT, help="Filename format, e.g. {index:04d}.png or {prefix}_{index:04d}.png.")
    parser.add_argument("--start-index", type=int, default=DEFAULT_START_INDEX, help="First filename index when no larger existing index is found.")
    parser.add_argument("--smartcar-title", default="SmartCar_VR", help="Title text of SmartCar window.")
    parser.add_argument("--openmv-title", default="OpenMV IDE", help="Title text of OpenMV IDE window.")
    parser.add_argument("--load-button", type=parse_xy, default=SMARTCAR_LOAD_BUTTON_XY, help="SmartCar load button x,y.")
    parser.add_argument("--crop", type=parse_crop, default=OPENMV_FRAME_CROP, help="OpenMV crop x,y,width,height.")
    parser.add_argument("--load-button-mode", choices=("screen", "window"), default=SMARTCAR_LOAD_BUTTON_MODE)
    parser.add_argument("--crop-mode", choices=("screen", "window"), default=OPENMV_FRAME_CROP_MODE)
    parser.add_argument("--after-click-delay", type=float, default=DEFAULT_AFTER_CLICK_DELAY)
    parser.add_argument("--after-focus-delay", type=float, default=DEFAULT_AFTER_FOCUS_DELAY)
    parser.add_argument("--restore-windows", action="store_true", help="Restore windows before focusing them.")
    return parser


def main() -> int:
    enable_dpi_awareness()
    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0.05

    parser = build_parser()
    args = parser.parse_args()

    try:
        if args.preview:
            save_preview(args)
        else:
            collect(args)
    except KeyboardInterrupt:
        print("\nStopped by user.")
        return 130
    except Exception as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
