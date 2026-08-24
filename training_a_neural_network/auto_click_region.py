import ctypes
import time


# 截图中显示的区域：左=801、上=885、宽=142、高=34
CLICK_X = 801 + 142 // 2
CLICK_Y = 885 + 34 // 2
INTERVAL_SECONDS = 1.0

VK_ESCAPE = 0x1B
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004

user32 = ctypes.windll.user32

# 截图坐标使用物理像素。禁用 Windows DPI 坐标虚拟化，
# 避免混合显示缩放导致点击位置偏移。
try:
    user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
except AttributeError:
    user32.SetProcessDPIAware()


def esc_pressed():
    return bool(user32.GetAsyncKeyState(VK_ESCAPE) & 0x8000)


def left_click(x, y):
    user32.SetCursorPos(x, y)
    user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
    user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)


def main():
    print(f"Clicking ({CLICK_X}, {CLICK_Y}) once per second. Press Esc to stop.")

    next_click = time.monotonic()
    while not esc_pressed():
        now = time.monotonic()
        if now >= next_click:
            left_click(CLICK_X, CLICK_Y)
            next_click = now + INTERVAL_SECONDS

        time.sleep(0.01)

    print("Stopped.")


if __name__ == "__main__":
    main()
