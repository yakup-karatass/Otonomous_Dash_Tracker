"""50/50 split-screen window placement helper for Linux X11 / Xwayland / WSLg.

Positions the OpenCV HUD GUI window on the left half of the screen and the
Gazebo simulation window on the right half using libX11 via ctypes (no extra
system packages or OS-specific dependencies required). Fails silently in
headless environments.
"""
import ctypes
from ctypes import POINTER, byref, c_char_p, c_int, c_long, c_ubyte, c_uint, c_ulong, c_void_p
import os


def compute_split_geometries(screen_w, screen_h, top_margin=0, bottom_margin=40):
    """Return (left_rect, right_rect) as (x, y, width, height) tuples."""
    sw = max(640, int(screen_w))
    sh = max(360, int(screen_h))
    usable_h = max(300, sh - int(top_margin) - int(bottom_margin))
    half_w = sw // 2
    left = (0, int(top_margin), half_w, usable_h)
    right = (half_w, int(top_margin), sw - half_w, usable_h)
    return left, right


class _X11Helper:
    """Minimal libX11 ctypes wrapper for querying screen size & placing windows."""

    def __init__(self):
        self.lib = None
        self.dpy = None
        self._atom_net_wm_name = 0
        self._atom_utf8 = 0
        if not os.environ.get("DISPLAY"):
            return
        try:
            lib = ctypes.CDLL("libX11.so.6")
        except OSError:
            return

        lib.XOpenDisplay.argtypes = [c_char_p]
        lib.XOpenDisplay.restype = c_void_p
        lib.XCloseDisplay.argtypes = [c_void_p]
        lib.XCloseDisplay.restype = c_int
        lib.XDefaultScreen.argtypes = [c_void_p]
        lib.XDefaultScreen.restype = c_int
        lib.XDisplayWidth.argtypes = [c_void_p, c_int]
        lib.XDisplayWidth.restype = c_int
        lib.XDisplayHeight.argtypes = [c_void_p, c_int]
        lib.XDisplayHeight.restype = c_int
        lib.XDefaultRootWindow.argtypes = [c_void_p]
        lib.XDefaultRootWindow.restype = c_ulong
        lib.XInternAtom.argtypes = [c_void_p, c_char_p, c_int]
        lib.XInternAtom.restype = c_ulong
        lib.XQueryTree.argtypes = [
            c_void_p, c_ulong, POINTER(c_ulong), POINTER(c_ulong),
            POINTER(POINTER(c_ulong)), POINTER(c_uint),
        ]
        lib.XQueryTree.restype = c_int
        lib.XFetchName.argtypes = [c_void_p, c_ulong, POINTER(c_char_p)]
        lib.XFetchName.restype = c_int
        lib.XGetWindowProperty.argtypes = [
            c_void_p, c_ulong, c_ulong, c_long, c_long, c_int, c_ulong,
            POINTER(c_ulong), POINTER(c_int), POINTER(c_ulong),
            POINTER(c_ulong), POINTER(POINTER(c_ubyte)),
        ]
        lib.XGetWindowProperty.restype = c_int
        lib.XFree.argtypes = [c_void_p]
        lib.XFree.restype = c_int
        lib.XMoveResizeWindow.argtypes = [c_void_p, c_ulong, c_int, c_int, c_uint, c_uint]
        lib.XMoveResizeWindow.restype = c_int
        lib.XFlush.argtypes = [c_void_p]
        lib.XFlush.restype = c_int

        dpy = lib.XOpenDisplay(None)
        if not dpy:
            return
        self.lib = lib
        self.dpy = dpy
        self._atom_net_wm_name = int(lib.XInternAtom(dpy, b"_NET_WM_NAME", 0))
        self._atom_utf8 = int(lib.XInternAtom(dpy, b"UTF8_STRING", 0))

    def close(self):
        if self.lib is not None and self.dpy:
            try:
                self.lib.XCloseDisplay(self.dpy)
            except Exception:
                pass
            self.dpy = None

    def screen_size(self, default=(1920, 1080)):
        if self.lib is None or not self.dpy:
            return default
        scr = self.lib.XDefaultScreen(self.dpy)
        w = int(self.lib.XDisplayWidth(self.dpy, scr))
        h = int(self.lib.XDisplayHeight(self.dpy, scr))
        return (w, h) if w > 0 and h > 0 else default

    def _window_title(self, win):
        # Check UTF-8 _NET_WM_NAME first (used by Qt/Gazebo on Ubuntu GNOME/X11)
        if self._atom_net_wm_name:
            actual_type = c_ulong()
            actual_fmt = c_int()
            n_items = c_ulong()
            bytes_after = c_ulong()
            prop = POINTER(c_ubyte)()
            status = self.lib.XGetWindowProperty(
                self.dpy, win, self._atom_net_wm_name, 0, 256, 0,
                self._atom_utf8 or 0, byref(actual_type), byref(actual_fmt),
                byref(n_items), byref(bytes_after), byref(prop),
            )
            if status == 0 and prop and n_items.value > 0:
                try:
                    raw = bytes(prop[i] for i in range(n_items.value))
                    title = raw.decode("utf-8", errors="ignore").strip("\x00")
                    if title:
                        return title
                finally:
                    self.lib.XFree(prop)
            elif prop:
                self.lib.XFree(prop)

        # Fallback to legacy WM_NAME
        name_ptr = c_char_p()
        if self.lib.XFetchName(self.dpy, win, byref(name_ptr)) and name_ptr.value:
            title = name_ptr.value.decode("utf-8", errors="ignore")
            self.lib.XFree(name_ptr)
            return title
        return ""

    def _find_windows(self, root, patterns, results, depth=0):
        if depth > 4:
            return
        title = self._window_title(root)
        if title:
            low = title.lower()
            for key, needles in patterns.items():
                if key not in results and any(n in low for n in needles):
                    results[key] = root

        r_ret = c_ulong()
        p_ret = c_ulong()
        children = POINTER(c_ulong)()
        n_children = c_uint(0)
        if not self.lib.XQueryTree(
            self.dpy, root, byref(r_ret), byref(p_ret), byref(children), byref(n_children)
        ):
            return
        try:
            for i in range(n_children.value):
                if len(results) == len(patterns):
                    break
                self._find_windows(children[i], patterns, results, depth + 1)
        finally:
            if children:
                self.lib.XFree(children)

    def place_windows(self, hud_title="Oval scenario"):
        """Place HUD window on left half and Gazebo window on right half.

        Returns (hud_placed: bool, gazebo_placed: bool).
        """
        if self.lib is None or not self.dpy:
            return False, False
        sw, sh = self.screen_size()
        left_rect, right_rect = compute_split_geometries(sw, sh)
        root = self.lib.XDefaultRootWindow(self.dpy)
        patterns = {
            "hud": (hud_title.lower(),),
            "gazebo": ("gazebo", "gz sim", "oval_course"),
        }
        found = {}
        self._find_windows(root, patterns, found)

        hud_ok = False
        gz_ok = False
        if "hud" in found:
            x, y, w, h = left_rect
            self.lib.XMoveResizeWindow(self.dpy, found["hud"], x, y, w, h)
            hud_ok = True
        if "gazebo" in found:
            x, y, w, h = right_rect
            self.lib.XMoveResizeWindow(self.dpy, found["gazebo"], x, y, w, h)
            gz_ok = True
        if hud_ok or gz_ok:
            self.lib.XFlush(self.dpy)
        return hud_ok, gz_ok


class SplitScreenManager:
    """Enforces 50/50 split-screen layout (GUI left, Gazebo right) at startup."""

    def __init__(self, hud_title="Oval scenario", max_attempts=20):
        self.hud_title = hud_title
        self.max_attempts = int(max_attempts)
        self.attempts = 0
        self.hud_initialized = False
        self.done = False
        self._x11 = None

    def _ensure_x11(self):
        if self._x11 is None:
            self._x11 = _X11Helper()
        return self._x11

    def get_left_geometry(self):
        sw, sh = self._ensure_x11().screen_size()
        left, _ = compute_split_geometries(sw, sh)
        return left

    def init_hud_window(self, cv2_module):
        """Create and initially position the OpenCV HUD window on the left half."""
        if self.hud_initialized:
            return
        x, y, w, h = self.get_left_geometry()
        cv2_module.namedWindow(self.hud_title, cv2_module.WINDOW_NORMAL)
        cv2_module.resizeWindow(self.hud_title, w, h)
        cv2_module.moveWindow(self.hud_title, x, y)
        self.hud_initialized = True

    def step(self):
        """Attempt to position both GUI (left) and Gazebo (right) windows."""
        if self.done:
            return
        self.attempts += 1
        hud_ok, gz_ok = self._ensure_x11().place_windows(self.hud_title)
        # Re-apply a couple of times after both are found so WM startup placement settles
        if (hud_ok and gz_ok and self.attempts >= 4) or self.attempts >= self.max_attempts:
            self.done = True
            self.close()

    def close(self):
        if self._x11 is not None:
            self._x11.close()
            self._x11 = None
