"""Run the local suite with recovery for delayed Chromium screencast frames.

Windows uses the software compositor tested with the v37d export. This opt-in
launcher changes capture transport only. The harness accepts real timestamped
pictures, advances the game, dispatches actions and measures wall time.
"""
import ctypes
import statistics
import sys
import time

import run_suite

RECOVERY_S = 0.040


def main():
    from gga import browser

    original_wait = browser.GameBrowser._shots_after
    recovery_times = []

    async def wait_for_picture(self, stamp_ms, quiet, wait_s):
        if quiet or not self.pictured or wait_s <= RECOVERY_S:
            return await original_wait(self, stamp_ms, quiet, wait_s)
        start = time.monotonic()
        fresh = await original_wait(self, stamp_ms, quiet, RECOVERY_S)
        if fresh:
            return fresh

        # The driver is still waiting on the same simulated frame. Reuse its
        # session, JPEG settings and timestamp filter after restarting capture.
        await self._cdp.send("Page.stopScreencast")
        await self._start_screencast()
        remaining = max(0.0, wait_s - (time.monotonic() - start))
        fresh = await original_wait(self, stamp_ms, quiet, remaining)
        recovery_times.append(time.monotonic() - start)
        return fresh

    flags = ["--disable-gpu", "--disable-gpu-compositing", "--disable-background-timer-throttling"]
    win = ctypes.WinDLL("winmm") if sys.platform == "win32" else None
    period = win is not None and win.timeBeginPeriod(1) == 0
    browser.CHROMIUM_ARGS.extend(flags)
    browser.GameBrowser._shots_after = wait_for_picture
    try:
        run_suite.main()
    finally:
        browser.GameBrowser._shots_after = original_wait
        del browser.CHROMIUM_ARGS[-len(flags):]
        if period:
            win.timeEndPeriod(1)
        if recovery_times:
            print(f"Capture recoveries: {len(recovery_times)}, median wait {statistics.median(recovery_times):.4f}s")
        else:
            print("Capture recoveries: 0")


if __name__ == "__main__":
    main()
