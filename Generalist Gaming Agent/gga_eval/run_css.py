"""Run the local suite with high-resolution Windows timers and software compositing.

The published harness still controls game time, input cadence, observations and
scoring. This option only changes OS scheduling and Chromium presentation.
"""
import ctypes
import sys
import run_suite


def main():
    from gga import browser

    win = ctypes.WinDLL("winmm") if sys.platform == "win32" else None
    period = win is not None and win.timeBeginPeriod(1) == 0
    flags = ["--disable-gpu", "--disable-gpu-compositing", "--disable-background-timer-throttling"]
    browser.CHROMIUM_ARGS.extend(flags)
    try:
        run_suite.main()
    finally:
        del browser.CHROMIUM_ARGS[-len(flags):]
        if period:
            win.timeEndPeriod(1)


if __name__ == "__main__":
    main()
