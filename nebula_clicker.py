#!/usr/bin/env python3
"""
Nebula Auto Clicker
===================
A themed, single-file desktop auto clicker.

Run:  python nebula_clicker.py
"""

from __future__ import annotations

import json
import os
import random
import sys
import threading
import time
import tkinter as tk
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional, Tuple

import customtkinter as ctk
from pynput import keyboard as pkeyboard
from pynput import mouse as pmouse

try:
    import cv2
    import mss
    import numpy as np

    # mss.mss() is deprecated from mss 10; mss.MSS doesn't exist before it.
    Screenshotter = getattr(mss, "MSS", None) or mss.mss
    HAS_VISION = True
except Exception:  # image targeting degrades gracefully rather than crashing at import
    HAS_VISION = False


# --------------------------------------------------------------------------------------
# Palette — hex values sampled from the nebula reference
# --------------------------------------------------------------------------------------
class C:
    VOID = "#07070F"          # black hole core
    BG = "#0B0D1A"            # deep space background
    SURFACE = "#12162B"       # grouped section cards
    SURFACE_ALT = "#191E3A"   # raised controls
    INPUT = "#161B33"         # entry fields
    BORDER = "#252C52"        # input borders
    BORDER_SOFT = "#1C2242"   # dividers / card outlines
    ACCENT = "#7C5CFF"        # violet — the one accent for primary actions
    ACCENT_HOVER = "#9179FF"
    ACCENT_DEEP = "#5B3FD9"
    CYAN = "#5CC8F5"          # accretion-ring glow
    TEXT = "#E9EBFA"          # core white
    TEXT_DIM = "#A9AFD4"
    TEXT_MUTED = "#767CA6"    # muted secondary
    DANGER = "#FF5C7A"
    SUCCESS = "#4ADE80"


PAD = 8  # 8px spacing grid; everything below is a multiple of this

REF_WIDTH = 768   # window width the layout was designed at -> widget scale 1.0
MIN_SCALE = 0.55  # smallest the UI is allowed to shrink to
MIN_WIDTH = 420
MIN_HEIGHT = 480


# --------------------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------------------
@dataclass
class Config:
    hours: str = "0"
    minutes: str = "0"
    seconds: str = "0"
    millis: str = "100"
    jitter_enabled: bool = False
    jitter_ms: str = "40"
    button: str = "Left"
    send_mode: str = "Mouse"        # "Mouse" | "Key"
    key_combo: str = ""             # e.g. "<ctrl>+<shift>+e" or "e"
    click_type: str = "Single"
    hold_ms: str = "50"
    repeat_mode: str = "until"      # "count" | "until"
    repeat_count: str = "1"
    position_mode: str = "current"  # "current" | "fixed" | "image"
    pos_x: str = "0"
    pos_y: str = "0"
    threshold: str = "0.85"
    hotkey_start: str = "<f6>"
    hotkey_stop: str = "<f7>"


def config_dir() -> Path:
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData/Roaming")
    elif sys.platform == "darwin":
        base = Path.home() / "Library/Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    d = base / "NebulaClicker"
    d.mkdir(parents=True, exist_ok=True)
    return d


CONFIG_PATH = config_dir() / "config.json"
TEMPLATE_PATH = config_dir() / "target.png"


def resource_path(relative_path: str) -> str:
    """Resolve a bundled asset both when run as a script and inside a PyInstaller exe."""
    base = getattr(sys, "_MEIPASS", None) or os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, relative_path)


ICON_PATH = resource_path(os.path.join("assets", "app_icon.ico"))


def load_config() -> Config:
    try:
        raw = json.loads(CONFIG_PATH.read_text("utf-8"))
    except Exception:
        raw = {}
    known = {k: v for k, v in raw.items() if k in Config.__dataclass_fields__}
    try:
        return Config(**known)
    except Exception:
        return Config()


def save_config(cfg: Config) -> None:
    try:
        CONFIG_PATH.write_text(json.dumps(asdict(cfg), indent=2), "utf-8")
    except Exception:
        pass


# --------------------------------------------------------------------------------------
# Validators
# --------------------------------------------------------------------------------------
Validator = Callable[[str], Tuple[bool, str]]


def uint_range(lo: int, hi: int, name: str) -> Validator:
    def v(s: str):
        s = s.strip()
        if not s:
            return False, f"{name} can't be blank"
        if not s.isdigit():
            return False, f"{name} must be a whole number"
        n = int(s)
        if n < lo or n > hi:
            return False, f"{name} must be between {lo} and {hi}"
        return True, ""

    return v


def int_range(lo: int, hi: int, name: str) -> Validator:
    def v(s: str):
        s = s.strip()
        if not s:
            return False, f"{name} can't be blank"
        try:
            n = int(s)
        except ValueError:
            return False, f"{name} must be a whole number"
        if n < lo or n > hi:
            return False, f"{name} must be between {lo} and {hi}"
        return True, ""

    return v


def float_range(lo: float, hi: float, name: str) -> Validator:
    def v(s: str):
        s = s.strip()
        try:
            n = float(s)
        except ValueError:
            return False, f"{name} must be a number"
        if n < lo or n > hi:
            return False, f"{name} must be between {lo:g} and {hi:g}"
        return True, ""

    return v


# --------------------------------------------------------------------------------------
# On-screen template matching
# --------------------------------------------------------------------------------------
def is_featureless(img) -> bool:
    """Flat captures break normalised matching — zero variance scores 1.0 everywhere."""
    return float(np.std(img)) < 3.0


class TemplateFinder:
    """Locates a saved reference image anywhere on the virtual desktop."""

    def __init__(self, path: str, threshold: float):
        self.threshold = threshold
        self.template = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if self.template is None:
            raise RuntimeError("Target image could not be read")
        if is_featureless(self.template):
            raise RuntimeError("Target image has no detail — capture a region with an edge or icon")
        self.h, self.w = self.template.shape[:2]
        self.sct = Screenshotter()  # must be constructed on the thread that grabs
        self.screen = self.sct.monitors[0]  # index 0 = all monitors combined
        self._last: Optional[Tuple[int, int]] = None

    def _match(self, region) -> Optional[Tuple[int, int]]:
        shot = self.sct.grab(region)
        frame = np.ascontiguousarray(np.asarray(shot)[:, :, :3])  # BGRA -> BGR
        if frame.shape[0] < self.h or frame.shape[1] < self.w:
            return None
        res = cv2.matchTemplate(frame, self.template, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if score < self.threshold:
            return None
        left = region["left"] + loc[0]
        top = region["top"] + loc[1]
        self._last = (left, top)
        return left + self.w // 2, top + self.h // 2

    def _roi(self, last: Tuple[int, int]):
        pad = 64
        s = self.screen
        l = max(s["left"], last[0] - pad)
        t = max(s["top"], last[1] - pad)
        r = min(s["left"] + s["width"], last[0] + self.w + pad)
        b = min(s["top"] + s["height"], last[1] + self.h + pad)
        if r - l < self.w or b - t < self.h:
            return s
        return {"left": l, "top": t, "width": r - l, "height": b - t}

    def locate(self) -> Optional[Tuple[int, int]]:
        # Re-scan a small box around the previous hit first; full-screen grabs are the
        # slow part, so this keeps steady targets cheap.
        if self._last is not None:
            hit = self._match(self._roi(self._last))
            if hit:
                return hit
            self._last = None
        return self._match(self.screen)

    def close(self):
        try:
            self.sct.close()
        except Exception:
            pass


# --------------------------------------------------------------------------------------
# Click engine
# --------------------------------------------------------------------------------------
BUTTONS = {
    "Left": pmouse.Button.left,
    "Right": pmouse.Button.right,
    "Middle": pmouse.Button.middle,
}


@dataclass
class RunParams:
    button: object
    send_mode: str
    keys: list          # pynput key objects, modifiers first; empty in Mouse mode
    click_type: str
    hold: float
    interval: float
    jitter: float
    repeat_mode: str
    repeat_count: int
    position_mode: str
    x: int
    y: int
    template: Optional[str]
    threshold: float


class ClickEngine:
    """Runs the click loop off the UI thread. State is polled, never pushed into Tk."""

    def __init__(self):
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._mouse = pmouse.Controller()
        self._kb = pkeyboard.Controller()
        self.count = 0
        self.notice = ""

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, params: RunParams) -> None:
        if self.running:
            return
        self._stop.clear()
        self.count = 0
        self.notice = ""
        self._thread = threading.Thread(target=self._run, args=(params,), daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _press(self, p: RunParams) -> None:
        if p.send_mode == "Key":
            for k in p.keys:  # modifiers first, so the combo lands as one chord
                self._kb.press(k)
        else:
            self._mouse.press(p.button)

    def _release(self, p: RunParams) -> None:
        if p.send_mode == "Key":
            for k in reversed(p.keys):  # and come off last
                try:
                    self._kb.release(k)
                except Exception:
                    pass  # release every remaining key even if one fails
        else:
            self._mouse.release(p.button)

    def _tap(self, p: RunParams) -> None:
        if p.send_mode == "Key":
            self._press(p)
            self._release(p)
        else:
            self._mouse.click(p.button, 1)

    def _click(self, p: RunParams) -> None:
        if p.click_type == "Single":
            self._tap(p)
        elif p.click_type == "Double":
            # A short gap between the two; back-to-back presses are missed by
            # some apps that measure the interval themselves.
            self._tap(p)
            time.sleep(0.03)
            self._tap(p)
        else:  # Hold
            self._press(p)
            try:
                self._stop.wait(p.hold)
            finally:
                self._release(p)  # never leave a button or key stuck down

    def _run(self, p: RunParams) -> None:
        finder = None
        try:
            if p.position_mode == "image":
                finder = TemplateFinder(p.template, p.threshold)
            while not self._stop.is_set():
                if p.position_mode == "fixed":
                    self._mouse.position = (p.x, p.y)
                    time.sleep(0.004)  # let the OS settle the cursor before clicking
                elif p.position_mode == "image":
                    hit = finder.locate()
                    if hit is None:
                        self.notice = "Searching — target not on screen"
                        if self._stop.wait(max(p.interval, 0.15)):
                            break
                        continue
                    self.notice = ""
                    self._mouse.position = hit
                    time.sleep(0.004)

                self._click(p)
                self.count += 1

                if p.repeat_mode == "count" and self.count >= p.repeat_count:
                    break

                delay = p.interval
                if p.jitter > 0:
                    delay = max(0.0, delay + random.uniform(-p.jitter, p.jitter))
                if delay > 0 and self._stop.wait(delay):
                    break
        except Exception as exc:
            self.notice = f"Stopped: {exc}"
        finally:
            if finder:
                finder.close()
            self._stop.set()


# --------------------------------------------------------------------------------------
# Screen pickers
# --------------------------------------------------------------------------------------
def virtual_bounds(fallback: tk.Misc) -> Tuple[int, int, int, int]:
    if HAS_VISION:
        try:
            with Screenshotter() as sct:
                m = sct.monitors[0]
                return m["left"], m["top"], m["width"], m["height"]
        except Exception:
            pass
    return 0, 0, fallback.winfo_screenwidth(), fallback.winfo_screenheight()


class _Overlay(tk.Toplevel):
    """Translucent full-desktop layer used by both pickers."""

    def __init__(self, master: tk.Misc, hint: str):
        super().__init__(master)
        l, t, w, h = virtual_bounds(master)
        self.overrideredirect(True)
        self.geometry(f"{w}x{h}+{l}+{t}")
        self.attributes("-topmost", True)
        try:
            self.attributes("-alpha", 0.28)
        except tk.TclError:
            pass
        self.configure(bg=C.VOID)
        self.canvas = tk.Canvas(self, bg=C.VOID, highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.create_text(
            w // 2, 40, text=hint, fill=C.TEXT, font=("TkDefaultFont", 15, "bold")
        )
        self.bind("<Escape>", lambda _e: self.destroy())
        self.after(10, self.focus_force)
        self.grab_set()


class PointPicker(_Overlay):
    def __init__(self, master, on_pick: Callable[[int, int], None]):
        super().__init__(master, "Click a point to capture it  ·  Esc to cancel")
        self.on_pick = on_pick
        self._readout = self.canvas.create_text(
            0, 0, text="", fill=C.CYAN, font=("TkDefaultFont", 12, "bold"), anchor="nw"
        )
        self._vline = self.canvas.create_line(0, 0, 0, 0, fill=C.ACCENT, width=1)
        self._hline = self.canvas.create_line(0, 0, 0, 0, fill=C.ACCENT, width=1)
        self.canvas.bind("<Motion>", self._move)
        self.canvas.bind("<Button-1>", self._click)

    def _move(self, e):
        w = self.canvas.winfo_width()
        h = self.canvas.winfo_height()
        self.canvas.coords(self._vline, e.x, 0, e.x, h)
        self.canvas.coords(self._hline, 0, e.y, w, e.y)
        self.canvas.coords(self._readout, e.x + 14, e.y + 14)
        self.canvas.itemconfigure(self._readout, text=f"X {e.x_root}   Y {e.y_root}")

    def _click(self, e):
        x, y = e.x_root, e.y_root
        self.destroy()
        self.on_pick(x, y)


class RegionPicker(_Overlay):
    def __init__(self, master, on_region: Callable[[dict], None]):
        super().__init__(master, "Drag a box around the element  ·  Esc to cancel")
        self.on_region = on_region
        self._start = None
        self._rect = None
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._drag)
        self.canvas.bind("<ButtonRelease-1>", self._release)

    def _press(self, e):
        self._start = (e.x, e.y, e.x_root, e.y_root)
        self._rect = self.canvas.create_rectangle(
            e.x, e.y, e.x, e.y, outline=C.CYAN, width=2
        )

    def _drag(self, e):
        if self._rect:
            self.canvas.coords(self._rect, self._start[0], self._start[1], e.x, e.y)

    def _release(self, e):
        if not self._start:
            return
        _, _, rx, ry = self._start
        left, top = min(rx, e.x_root), min(ry, e.y_root)
        w, h = abs(e.x_root - rx), abs(e.y_root - ry)
        self.destroy()
        if w < 8 or h < 8:
            return
        self.on_region({"left": left, "top": top, "width": w, "height": h})


# --------------------------------------------------------------------------------------
# Hotkeys
# --------------------------------------------------------------------------------------
def key_to_token(key) -> Optional[str]:
    if isinstance(key, pkeyboard.Key):
        return f"<{key.name}>"
    if isinstance(key, pkeyboard.KeyCode) and key.char:
        ch = key.char
        if ch.isprintable() and not ch.isspace():
            return ch.lower()
    return None


MODIFIERS = {
    pkeyboard.Key.ctrl, pkeyboard.Key.ctrl_l, pkeyboard.Key.ctrl_r,
    pkeyboard.Key.alt, pkeyboard.Key.alt_l, pkeyboard.Key.alt_r, pkeyboard.Key.alt_gr,
    pkeyboard.Key.shift, pkeyboard.Key.shift_l, pkeyboard.Key.shift_r,
    pkeyboard.Key.cmd, pkeyboard.Key.cmd_l, pkeyboard.Key.cmd_r,
}


def parse_combo(combo: str) -> list:
    """'<ctrl>+<shift>+e' -> [Key.ctrl, Key.shift, KeyCode('e')]. Raises on nonsense."""
    keys = pkeyboard.HotKey.parse(combo)
    if not keys:
        raise ValueError("empty key combination")
    return keys


def pretty_hotkey(hk: str) -> str:
    out = []
    for part in hk.split("+"):
        part = part.strip().strip("<>")
        out.append(part.replace("_", " ").title())
    return "+".join(out)


class HotkeyManager:
    def __init__(self):
        self._listener: Optional[pkeyboard.GlobalHotKeys] = None

    def rebind(self, mapping: dict) -> Tuple[bool, str]:
        self.stop()
        try:
            self._listener = pkeyboard.GlobalHotKeys(mapping)
            self._listener.daemon = True
            self._listener.start()
            return True, ""
        except Exception as exc:
            self._listener = None
            return False, str(exc)

    def stop(self):
        if self._listener:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None


class HotkeyCapture:
    """Grabs the next key combination globally, so the window needn't hold focus."""

    def __init__(self, on_done: Callable[[Optional[str]], None]):
        self.on_done = on_done
        self._mods: set = set()
        self._fired = False
        self.listener = pkeyboard.Listener(on_press=self._press, on_release=self._release)
        self.listener.daemon = True
        self.listener.start()

    def _canon(self, key):
        try:
            return self.listener.canonical(key)
        except Exception:
            return key

    def _press(self, key):
        if key in MODIFIERS:
            self._mods.add(key)
            return
        if key == pkeyboard.Key.esc:
            self._finish(None)
            return
        token = key_to_token(self._canon(key))
        if not token:
            return
        parts = []
        names = {getattr(k, "name", "") for k in self._mods}
        if any(n.startswith("ctrl") for n in names):
            parts.append("<ctrl>")
        if any(n.startswith("alt") for n in names):
            parts.append("<alt>")
        if any(n.startswith("shift") for n in names):
            parts.append("<shift>")
        if any(n.startswith("cmd") for n in names):
            parts.append("<cmd>")
        parts.append(token)
        self._finish("+".join(parts))

    def _release(self, key):
        self._mods.discard(key)

    def cancel(self):
        self._finish(None)

    def _finish(self, value):
        if self._fired:
            return
        self._fired = True
        try:
            self.listener.stop()
        except Exception:
            pass
        self.on_done(value)


# --------------------------------------------------------------------------------------
# UI building blocks
# --------------------------------------------------------------------------------------
class Section(ctk.CTkFrame):
    def __init__(self, master, title: str, app: "App"):
        super().__init__(
            master, fg_color=C.SURFACE, corner_radius=12,
            border_width=1, border_color=C.BORDER_SOFT,
        )
        self.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            self, text=title.upper(), font=app.f_section,
            text_color=C.TEXT_MUTED, anchor="w",
        ).grid(row=0, column=0, sticky="ew", padx=PAD * 2, pady=(PAD * 1.5, PAD * 0.75))
        ctk.CTkFrame(self, height=1, fg_color=C.BORDER_SOFT).grid(
            row=1, column=0, sticky="ew", padx=PAD * 2
        )
        self.body = ctk.CTkFrame(self, fg_color="transparent")
        self.body.grid(row=2, column=0, sticky="nsew", padx=PAD * 2, pady=(PAD * 1.5, PAD * 1.5))
        self.err = ctk.CTkLabel(self, text="", font=app.f_err, text_color=C.DANGER, anchor="w")
        self.err.grid(row=3, column=0, sticky="ew", padx=PAD * 2, pady=(0, PAD))
        self.err.grid_remove()

    def set_error(self, msg: str):
        if msg:
            self.err.configure(text=msg)
            self.err.grid()
        else:
            self.err.grid_remove()


class Field(ctk.CTkEntry):
    """Entry that paints its own border red and reports its message to its section."""

    def __init__(self, master, app: "App", var: tk.StringVar, validator: Validator,
                 section: str, width: int = 64):
        super().__init__(
            master, textvariable=var, width=width, height=32, corner_radius=6,
            justify="center", font=app.f_body, fg_color=C.INPUT, text_color=C.TEXT,
            border_color=C.BORDER, border_width=1,
        )
        self.var = var
        self.validator = validator
        self.section = section
        self.error = ""
        app.fields.append(self)
        var.trace_add("write", lambda *_: app.refresh())

    def check(self) -> bool:
        ok, msg = self.validator(self.var.get())
        if str(self.cget("state")) == "disabled":
            ok, msg = True, ""
        self.error = msg
        self.configure(border_color=C.BORDER if ok else C.DANGER)
        return ok


# --------------------------------------------------------------------------------------
# Application
# --------------------------------------------------------------------------------------
class App(ctk.CTk):
    def __init__(self):
        super().__init__(fg_color=C.BG)
        self._ready = False
        self.fields: list[Field] = []
        self.engine = ClickEngine()
        self.hotkeys = HotkeyManager()
        self._capture: Optional[HotkeyCapture] = None
        self._capture_error = ""
        self._was_running = False

        cfg = load_config()
        self._build_fonts()

        self.title("Stopped — Nebula Auto Clicker")
        if sys.platform.startswith("win") and os.path.exists(ICON_PATH):
            try:
                self.iconbitmap(ICON_PATH)
            except tk.TclError:
                pass
        self.geometry("768x900")
        self.minsize(MIN_WIDTH, MIN_HEIGHT)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.grid_columnconfigure(0, weight=1)
        # Without this, Tk snaps the window back to its content's natural/unscaled
        # size whenever CTk's scaling machinery loosens minsize/maxsize — we want the
        # window size to drive the content scale, not the other way around.
        self.grid_propagate(False)

        self._scale = 1.0
        self._resize_job: Optional[str] = None

        self._make_vars(cfg)
        self._build()
        self._ready = True

        self._rebind_hotkeys()
        self.refresh()
        self._poll()
        # add="+": CTk's own Configure binding tracks _current_width/_current_height
        # for its internal scaling math — replacing it (no add="+") would freeze those
        # and make set_widget_scaling() snap the window back to a stale size.
        self.bind("<Configure>", self._on_root_configure, add="+")

    # ---------------------------------------------------------------- fonts & vars
    def _build_fonts(self):
        fam = (
            "Segoe UI" if sys.platform.startswith("win")
            else "SF Pro Text" if sys.platform == "darwin"
            else "DejaVu Sans"
        )
        self.f_title = ctk.CTkFont(family=fam, size=19, weight="bold")
        self.f_section = ctk.CTkFont(family=fam, size=11, weight="bold")
        self.f_body = ctk.CTkFont(family=fam, size=13)
        self.f_label = ctk.CTkFont(family=fam, size=13)
        self.f_button = ctk.CTkFont(family=fam, size=14, weight="bold")
        self.f_small = ctk.CTkFont(family=fam, size=11)
        self.f_err = ctk.CTkFont(family=fam, size=11)
        self.f_mono = ctk.CTkFont(family="Consolas" if sys.platform.startswith("win") else "Monospace", size=12, weight="bold")

    def _make_vars(self, c: Config):
        S = tk.StringVar
        self.v_hours = S(value=c.hours)
        self.v_mins = S(value=c.minutes)
        self.v_secs = S(value=c.seconds)
        self.v_ms = S(value=c.millis)
        self.v_jit_on = tk.BooleanVar(value=c.jitter_enabled)
        self.v_jit = S(value=c.jitter_ms)
        self.v_btn = S(value=c.button)
        self.v_send = S(value=c.send_mode)
        self.key_combo = c.key_combo
        self.v_type = S(value=c.click_type)
        self.v_hold = S(value=c.hold_ms)
        self.v_repeat_mode = S(value=c.repeat_mode)
        self.v_repeat_n = S(value=c.repeat_count)
        self.v_pos_mode = S(value=c.position_mode)
        self.v_x = S(value=c.pos_x)
        self.v_y = S(value=c.pos_y)
        self.v_thresh = S(value=c.threshold)
        self.hk_start = c.hotkey_start
        self.hk_stop = c.hotkey_stop
        for v in (self.v_jit_on, self.v_btn, self.v_send, self.v_type, self.v_repeat_mode,
                  self.v_pos_mode):
            v.trace_add("write", lambda *_: self.refresh())

    def _current_config(self) -> Config:
        return Config(
            hours=self.v_hours.get(), minutes=self.v_mins.get(), seconds=self.v_secs.get(),
            millis=self.v_ms.get(), jitter_enabled=self.v_jit_on.get(), jitter_ms=self.v_jit.get(),
            button=self.v_btn.get(), send_mode=self.v_send.get(), key_combo=self.key_combo,
            click_type=self.v_type.get(), hold_ms=self.v_hold.get(),
            repeat_mode=self.v_repeat_mode.get(), repeat_count=self.v_repeat_n.get(),
            position_mode=self.v_pos_mode.get(), pos_x=self.v_x.get(), pos_y=self.v_y.get(),
            threshold=self.v_thresh.get(), hotkey_start=self.hk_start, hotkey_stop=self.hk_stop,
        )

    # ---------------------------------------------------------------- widget helpers
    def _label(self, master, text, muted=False, font=None):
        return ctk.CTkLabel(
            master, text=text, font=font or self.f_label,
            text_color=C.TEXT_MUTED if muted else C.TEXT_DIM, anchor="w",
        )

    def _radio(self, master, text, var, value):
        return ctk.CTkRadioButton(
            master, text=text, variable=var, value=value, font=self.f_label,
            text_color=C.TEXT, fg_color=C.ACCENT, hover_color=C.ACCENT_HOVER,
            border_color=C.BORDER, radiobutton_width=18, radiobutton_height=18,
            border_width_checked=5, border_width_unchecked=1,
        )

    def _menu(self, master, var, values, width=140):
        return ctk.CTkOptionMenu(
            master, variable=var, values=values, width=width, height=32,
            corner_radius=6, font=self.f_body, text_color=C.TEXT,
            fg_color=C.INPUT, button_color=C.SURFACE_ALT, button_hover_color=C.ACCENT_DEEP,
            dropdown_fg_color=C.SURFACE_ALT, dropdown_hover_color=C.ACCENT_DEEP,
            dropdown_text_color=C.TEXT, dropdown_font=self.f_body,
        )

    def _ghost(self, master, text, cmd, width=130):
        return ctk.CTkButton(
            master, text=text, command=cmd, width=width, height=32, corner_radius=8,
            font=self.f_body, fg_color="transparent", hover_color=C.SURFACE_ALT,
            text_color=C.TEXT_DIM, border_width=1, border_color=C.BORDER,
        )

    # ---------------------------------------------------------------- layout
    def _build(self):
        # Only the form scrolls. Header, actions and status stay pinned, so Start/Stop
        # can never be scrolled out of reach and error rows can grow freely.
        self.grid_rowconfigure(1, weight=1)
        self._build_header()

        body = ctk.CTkScrollableFrame(
            self, fg_color="transparent", corner_radius=0,
            scrollbar_button_color=C.BORDER, scrollbar_button_hover_color=C.ACCENT_DEEP,
        )
        body.grid(row=1, column=0, sticky="nsew", padx=PAD, pady=0)
        body.grid_columnconfigure(0, weight=1)

        self._build_interval(body)

        mid = ctk.CTkFrame(body, fg_color="transparent")
        mid.grid(row=1, column=0, sticky="ew", padx=PAD, pady=(0, PAD * 1.5))
        mid.grid_columnconfigure((0, 1), weight=1, uniform="mid")
        self._build_options(mid)
        self._build_repeat(mid)

        self._build_position(body)
        self._build_hotkeys(body)
        self._build_actions()
        self._build_status()

    def _build_header(self):
        head = ctk.CTkFrame(self, fg_color="transparent")
        head.grid(row=0, column=0, sticky="ew", padx=PAD * 2, pady=(PAD * 2, PAD * 1.5))
        head.grid_columnconfigure(1, weight=1)

        logo = tk.Canvas(head, width=40, height=40, bg=C.BG, highlightthickness=0)
        for r, col in [
            (19, "#141033"), (16, "#2A1F6B"), (13, C.ACCENT_DEEP), (10.5, C.ACCENT),
            (8.5, C.CYAN), (7, "#E4F4FF"), (4.6, C.VOID),
        ]:
            logo.create_oval(20 - r, 20 - r, 20 + r, 20 + r, fill=col, outline="")
        logo.grid(row=0, column=0, rowspan=2, padx=(0, PAD * 1.5))

        ctk.CTkLabel(head, text="Nebula Auto Clicker", font=self.f_title,
                     text_color=C.TEXT, anchor="w").grid(row=0, column=1, sticky="w")
        self._label(head, "Automated clicking for repetitive on-screen tasks",
                    muted=True, font=self.f_small).grid(row=1, column=1, sticky="w")

        self.pill = ctk.CTkLabel(
            head, text="  Stopped  ", font=self.f_section, text_color=C.TEXT_MUTED,
            fg_color=C.SURFACE, corner_radius=12, height=26,
        )
        self.pill.grid(row=0, column=2, rowspan=2, sticky="e")

    def _build_interval(self, parent):
        self.sec_interval = Section(parent, "Click interval", self)
        self.sec_interval.grid(row=0, column=0, sticky="ew", padx=PAD, pady=(0, PAD * 1.5))
        b = self.sec_interval.body

        specs = [
            (self.v_hours, "hours", uint_range(0, 99, "Hours")),
            (self.v_mins, "mins", uint_range(0, 59, "Minutes")),
            (self.v_secs, "secs", uint_range(0, 59, "Seconds")),
            (self.v_ms, "milliseconds", uint_range(0, 999, "Milliseconds")),
        ]
        for i, (var, lab, val) in enumerate(specs):
            Field(b, self, var, val, "interval").grid(row=0, column=i * 2, padx=(0, PAD))
            self._label(b, lab).grid(row=0, column=i * 2 + 1, padx=(0, PAD * 2), sticky="w")

        row = ctk.CTkFrame(b, fg_color="transparent")
        row.grid(row=1, column=0, columnspan=8, sticky="w", pady=(PAD * 1.5, 0))
        ctk.CTkCheckBox(
            row, text="Random jitter  ±", variable=self.v_jit_on, font=self.f_label,
            text_color=C.TEXT, fg_color=C.ACCENT, hover_color=C.ACCENT_HOVER,
            checkmark_color=C.VOID, border_color=C.BORDER, border_width=1,
            checkbox_width=18, checkbox_height=18, corner_radius=4,
        ).grid(row=0, column=0, padx=(0, PAD))
        self.f_jitter = Field(row, self, self.v_jit, uint_range(0, 60000, "Jitter"), "interval")
        self.f_jitter.grid(row=0, column=1, padx=(0, PAD))
        self._label(row, "milliseconds").grid(row=0, column=2, sticky="w")
        self._label(row, "— varies each wait so the timing isn't perfectly even",
                    muted=True, font=self.f_small).grid(row=0, column=3, padx=(PAD * 2, 0), sticky="w")

    def _build_options(self, parent):
        self.sec_options = Section(parent, "Click options", self)
        self.sec_options.grid(row=0, column=0, sticky="nsew", padx=(0, PAD))
        b = self.sec_options.body
        b.grid_columnconfigure(1, weight=1)

        self._label(b, "Send").grid(row=0, column=0, sticky="w", pady=(0, PAD))
        self._menu(b, self.v_send, ["Mouse", "Key"]).grid(
            row=0, column=1, sticky="e", pady=(0, PAD))

        # Row 1 swaps between the two, rather than greying one out next to the other.
        self.lbl_btn = self._label(b, "Mouse button")
        self.menu_btn = self._menu(b, self.v_btn, ["Left", "Right", "Middle"])

        self.lbl_key = self._label(b, "Key")
        self.key_row = ctk.CTkFrame(b, fg_color="transparent")
        self.chip_key = ctk.CTkLabel(self.key_row, text="", font=self.f_mono, text_color=C.CYAN,
                                     fg_color=C.INPUT, corner_radius=6, width=104, height=32)
        self.chip_key.grid(row=0, column=0, padx=(0, PAD))
        self.btn_set_key = self._ghost(self.key_row, "Set",
                                       lambda: self._capture_hotkey("key"), width=56)
        self.btn_set_key.grid(row=0, column=1)

        self._label(b, "Click type").grid(row=2, column=0, sticky="w", pady=(0, PAD))
        self._menu(b, self.v_type, ["Single", "Double", "Hold"]).grid(
            row=2, column=1, sticky="e", pady=(0, PAD))

        self._label(b, "Hold for").grid(row=3, column=0, sticky="w")
        holder = ctk.CTkFrame(b, fg_color="transparent")
        holder.grid(row=3, column=1, sticky="e")
        self.f_hold = Field(holder, self, self.v_hold, uint_range(1, 600000, "Hold time"), "options")
        self.f_hold.grid(row=0, column=0, padx=(0, PAD))
        self.lbl_hold = self._label(holder, "ms", muted=True)
        self.lbl_hold.grid(row=0, column=1, sticky="w")

    def _build_repeat(self, parent):
        self.sec_repeat = Section(parent, "Click repeat", self)
        self.sec_repeat.grid(row=0, column=1, sticky="nsew", padx=(PAD, 0))
        b = self.sec_repeat.body

        self._radio(b, "Repeat", self.v_repeat_mode, "count").grid(
            row=0, column=0, sticky="w", pady=(0, PAD))
        self.f_count = Field(b, self, self.v_repeat_n, uint_range(1, 10_000_000, "Repeat count"),
                             "repeat", width=88)
        self.f_count.grid(row=0, column=1, padx=PAD, pady=(0, PAD))
        self._label(b, "times").grid(row=0, column=2, sticky="w", pady=(0, PAD))

        self._radio(b, "Repeat until stopped", self.v_repeat_mode, "until").grid(
            row=1, column=0, columnspan=3, sticky="w", pady=(0, PAD))
        self._label(b, "Use the stop hotkey to end an unlimited run.", muted=True,
                    font=self.f_small).grid(row=2, column=0, columnspan=3, sticky="w",
                                            pady=(PAD, 0))

    def _build_position(self, parent):
        self.sec_pos = Section(parent, "Cursor position", self)
        self.sec_pos.grid(row=2, column=0, sticky="ew", padx=PAD, pady=(0, PAD * 1.5))
        b = self.sec_pos.body
        b.grid_columnconfigure(3, weight=1)

        self._radio(b, "Current location", self.v_pos_mode, "current").grid(
            row=0, column=0, columnspan=4, sticky="w", pady=(0, PAD * 1.5))

        self._radio(b, "Fixed point", self.v_pos_mode, "fixed").grid(row=1, column=0, sticky="w")
        self.btn_pick = self._ghost(b, "Pick location", self._pick_point)
        self.btn_pick.grid(row=1, column=1, padx=PAD * 2)
        coords = ctk.CTkFrame(b, fg_color="transparent")
        coords.grid(row=1, column=2, sticky="w")
        self._label(coords, "X").grid(row=0, column=0, padx=(0, PAD * 0.5))
        self.f_x = Field(coords, self, self.v_x, int_range(-32000, 32000, "X"), "position", width=76)
        self.f_x.grid(row=0, column=1, padx=(0, PAD * 2))
        self._label(coords, "Y").grid(row=0, column=2, padx=(0, PAD * 0.5))
        self.f_y = Field(coords, self, self.v_y, int_range(-32000, 32000, "Y"), "position", width=76)
        self.f_y.grid(row=0, column=3)

        ctk.CTkFrame(b, height=1, fg_color=C.BORDER_SOFT).grid(
            row=2, column=0, columnspan=4, sticky="ew", pady=PAD * 1.5)

        self._radio(b, "Image target", self.v_pos_mode, "image").grid(row=3, column=0, sticky="w")
        self.btn_capture = self._ghost(b, "Capture target", self._capture_target)
        self.btn_capture.grid(row=3, column=1, padx=PAD * 2)
        thr = ctk.CTkFrame(b, fg_color="transparent")
        thr.grid(row=3, column=2, sticky="w")
        self._label(thr, "Match").grid(row=0, column=0, padx=(0, PAD * 0.5))
        self.f_thresh = Field(thr, self, self.v_thresh, float_range(0.5, 1.0, "Match"),
                              "position", width=76)
        self.f_thresh.grid(row=0, column=1)
        self.lbl_target = self._label(b, "", muted=True, font=self.f_small)
        self.lbl_target.grid(row=3, column=3, sticky="w", padx=(PAD * 2, 0))

        self.lbl_pos_hint = self._label(b, "", muted=True, font=self.f_small)
        self.lbl_pos_hint.grid(
            row=4, column=0, columnspan=4, sticky="w", pady=(PAD * 1.5, 0))

    def _build_hotkeys(self, parent):
        self.sec_keys = Section(parent, "Hotkeys", self)
        self.sec_keys.grid(row=3, column=0, sticky="ew", padx=PAD, pady=(0, PAD * 1.5))
        b = self.sec_keys.body
        b.grid_columnconfigure(6, weight=1)

        self._label(b, "Start").grid(row=0, column=0, padx=(0, PAD))
        self.chip_start = ctk.CTkLabel(b, text="", font=self.f_mono, text_color=C.CYAN,
                                       fg_color=C.INPUT, corner_radius=6, width=110, height=32)
        self.chip_start.grid(row=0, column=1, padx=(0, PAD))
        self.btn_set_start = self._ghost(b, "Set", lambda: self._capture_hotkey("start"), width=64)
        self.btn_set_start.grid(row=0, column=2, padx=(0, PAD * 3))

        self._label(b, "Stop").grid(row=0, column=3, padx=(0, PAD))
        self.chip_stop = ctk.CTkLabel(b, text="", font=self.f_mono, text_color=C.CYAN,
                                      fg_color=C.INPUT, corner_radius=6, width=110, height=32)
        self.chip_stop.grid(row=0, column=4, padx=(0, PAD))
        self.btn_set_stop = self._ghost(b, "Set", lambda: self._capture_hotkey("stop"), width=64)
        self.btn_set_stop.grid(row=0, column=5)

        self.lbl_hk = self._label(b, "Hotkeys work while other windows are focused.",
                                  muted=True, font=self.f_small)
        self.lbl_hk.grid(row=1, column=0, columnspan=7, sticky="w", pady=(PAD * 1.5, 0))

    def _build_actions(self):
        wrap = ctk.CTkFrame(self, fg_color="transparent")
        wrap.grid(row=2, column=0, sticky="ew", padx=PAD * 2, pady=(PAD, PAD * 1.5))
        wrap.grid_columnconfigure((0, 1), weight=1, uniform="act")

        self.btn_start = ctk.CTkButton(
            wrap, text="Start", command=self._start, height=46, corner_radius=10,
            font=self.f_button, fg_color=C.ACCENT, hover_color=C.ACCENT_HOVER,
            text_color="#FFFFFF",
        )
        self.btn_start.grid(row=0, column=0, sticky="ew", padx=(0, PAD), pady=(0, PAD))

        self.btn_stop = ctk.CTkButton(
            wrap, text="Stop", command=self._stop, height=46, corner_radius=10,
            font=self.f_button, fg_color="transparent", hover_color=C.SURFACE_ALT,
            text_color=C.TEXT, border_width=1, border_color=C.BORDER,
        )
        self.btn_stop.grid(row=0, column=1, sticky="ew", padx=(PAD, 0), pady=(0, PAD))

        self._ghost(wrap, "Save settings", self._save).grid(
            row=1, column=0, sticky="ew", padx=(0, PAD))
        self._ghost(wrap, "Reset to defaults", self._reset).grid(
            row=1, column=1, sticky="ew", padx=(PAD, 0))

    def _build_status(self):
        bar = ctk.CTkFrame(self, fg_color=C.SURFACE, corner_radius=10, height=40)
        bar.grid(row=3, column=0, sticky="ew", padx=PAD * 2, pady=(0, PAD * 2))
        bar.grid_columnconfigure(1, weight=1)
        self.dot = ctk.CTkLabel(bar, text="●", font=self.f_body, text_color=C.TEXT_MUTED, width=14)
        self.dot.grid(row=0, column=0, padx=(PAD * 1.5, PAD), pady=PAD)
        self.lbl_status = self._label(bar, "Stopped", font=self.f_small)
        self.lbl_status.grid(row=0, column=1, sticky="w")
        self.lbl_count = ctk.CTkLabel(bar, text="0 clicks", font=self.f_small,
                                      text_color=C.TEXT_MUTED)
        self.lbl_count.grid(row=0, column=2, padx=(PAD, PAD * 1.5))

    # ---------------------------------------------------------------- validation
    def interval_seconds(self) -> float:
        def n(v):
            try:
                return int(v.get().strip() or 0)
            except ValueError:
                return 0
        return n(self.v_hours) * 3600 + n(self.v_mins) * 60 + n(self.v_secs) + n(self.v_ms) / 1000.0

    def refresh(self):
        """Sync enabled state, re-validate every field, gate the Start button."""
        if not self._ready:
            return

        mode = self.v_pos_mode.get()
        key_mode = self.v_send.get() == "Key"
        if key_mode:
            self.lbl_btn.grid_remove(); self.menu_btn.grid_remove()
            self.lbl_key.grid(row=1, column=0, sticky="w", pady=(0, PAD))
            self.key_row.grid(row=1, column=1, sticky="e", pady=(0, PAD))
        else:
            self.lbl_key.grid_remove(); self.key_row.grid_remove()
            self.lbl_btn.grid(row=1, column=0, sticky="w", pady=(0, PAD))
            self.menu_btn.grid(row=1, column=1, sticky="e", pady=(0, PAD))

        self.lbl_pos_hint.configure(text=(
            "Keystrokes go to whichever window has focus. Fixed point and image target "
            "just park the cursor there first — some games need it hovering."
            if key_mode else
            "Drag a box around a button or icon. The clicker finds it on screen "
            "each tick and clicks its centre."))

        self.f_hold.configure(state="normal" if self.v_type.get() == "Hold" else "disabled")
        self.lbl_hold.configure(text_color=C.TEXT_MUTED if self.v_type.get() == "Hold" else C.BORDER)
        self.f_jitter.configure(state="normal" if self.v_jit_on.get() else "disabled")
        self.f_count.configure(state="normal" if self.v_repeat_mode.get() == "count" else "disabled")
        for w in (self.f_x, self.f_y, self.btn_pick):
            w.configure(state="normal" if mode == "fixed" else "disabled")
        for w in (self.f_thresh, self.btn_capture):
            w.configure(state="normal" if (mode == "image" and HAS_VISION) else "disabled")

        has_target = TEMPLATE_PATH.exists()
        if not HAS_VISION:
            self.lbl_target.configure(text="opencv-python + mss not installed", text_color=C.TEXT_MUTED)
        elif has_target:
            self.lbl_target.configure(text="Target saved", text_color=C.SUCCESS)
        else:
            self.lbl_target.configure(text="No target captured", text_color=C.TEXT_MUTED)

        if not self._capture:  # would otherwise wipe the "Press keys…" prompt
            self.chip_start.configure(text=pretty_hotkey(self.hk_start))
            self.chip_stop.configure(text=pretty_hotkey(self.hk_stop))
            self.chip_key.configure(text=pretty_hotkey(self.key_combo) if self.key_combo else "—")
        self.btn_start.configure(text=f"Start  ({pretty_hotkey(self.hk_start)})")
        self.btn_stop.configure(text=f"Stop  ({pretty_hotkey(self.hk_stop)})")

        errors: dict[str, str] = {}
        for f in self.fields:
            if not f.check():
                errors.setdefault(f.section, f.error)

        if "interval" not in errors and self.interval_seconds() < 0.001:
            errors["interval"] = "Interval must be at least 1 ms"
        if self.hk_start == self.hk_stop:
            errors["keys"] = "Start and stop hotkeys must be different"
        if key_mode:
            if not self.key_combo:
                errors.setdefault("options", "Set a key to send")
            elif self.key_combo in (self.hk_start, self.hk_stop):
                # Synthetic keystrokes are seen by the global listener, so this would
                # toggle the run on every tick.
                errors.setdefault("options", "That is the start/stop hotkey — pick another key")
            else:
                try:
                    parse_combo(self.key_combo)
                except Exception:
                    errors.setdefault("options", "That key combination can't be sent")
        if mode == "image":
            if not HAS_VISION:
                errors.setdefault("position", "Install opencv-python and mss to use image targets")
            elif not has_target:
                errors.setdefault("position", "Capture a target image first")

        for key, sec in (
            ("interval", self.sec_interval), ("options", self.sec_options),
            ("repeat", self.sec_repeat), ("position", self.sec_pos), ("keys", self.sec_keys),
        ):
            sec.set_error(errors.get(key, ""))
        # Capture feedback is advisory: it shows, but only a real mode error blocks Start.
        if self._capture_error and "position" not in errors:
            self.sec_pos.set_error(self._capture_error)

        running = self.engine.running
        self.btn_start.configure(state="disabled" if (errors or running) else "normal")
        self.btn_stop.configure(state="normal" if running else "disabled")

    # ---------------------------------------------------------------- run control
    def _collect(self) -> RunParams:
        return RunParams(
            button=BUTTONS[self.v_btn.get()],
            send_mode=self.v_send.get(),
            keys=parse_combo(self.key_combo) if self.v_send.get() == "Key" else [],
            click_type=self.v_type.get(),
            hold=int(self.v_hold.get()) / 1000.0,
            interval=self.interval_seconds(),
            jitter=(int(self.v_jit.get()) / 1000.0) if self.v_jit_on.get() else 0.0,
            repeat_mode=self.v_repeat_mode.get(),
            repeat_count=int(self.v_repeat_n.get() or 1),
            position_mode=self.v_pos_mode.get(),
            x=int(self.v_x.get() or 0),
            y=int(self.v_y.get() or 0),
            template=str(TEMPLATE_PATH),
            threshold=float(self.v_thresh.get() or 0.85),
        )

    def _start(self):
        if self.engine.running or str(self.btn_start.cget("state")) == "disabled":
            return
        self._save()
        self.engine.start(self._collect())
        # Claim the rising edge here: a short run can finish between two polls, and the
        # poller would otherwise never see a transition and leave Start disabled.
        self._apply_running(True)

    def _stop(self):
        self.engine.stop()

    # ---------------------------------------------------------------- pickers
    def _pick_point(self):
        self.iconify()
        self.after(180, lambda: PointPicker(self, self._on_point))

    def _on_point(self, x: int, y: int):
        self.v_x.set(str(x))
        self.v_y.set(str(y))
        self.deiconify()

    def _capture_target(self):
        if not HAS_VISION:
            return
        self._capture_error = ""
        self.iconify()
        self.after(180, lambda: RegionPicker(self, self._on_region))

    def _on_region(self, region: dict):
        # Wait for the overlay to actually leave the screen before grabbing pixels.
        def grab():
            try:
                with Screenshotter() as sct:
                    shot = sct.grab(region)
                    img = np.ascontiguousarray(np.asarray(shot)[:, :, :3])
                if is_featureless(img):
                    self._capture_error = "That area has no detail to match — include an edge, icon, or text"
                else:
                    cv2.imwrite(str(TEMPLATE_PATH), img)
                    self._capture_error = ""
                    self.v_pos_mode.set("image")
            except Exception as exc:
                self._capture_error = f"Capture failed: {exc}"
            self.deiconify()
            self.refresh()

        self.after(220, grab)

    # ---------------------------------------------------------------- hotkeys
    def _rebind_hotkeys(self):
        ok, err = self.hotkeys.rebind({
            self.hk_start: lambda: self.after(0, self._start),
            self.hk_stop: lambda: self.after(0, self._stop),
        })
        self.lbl_hk.configure(
            text="Hotkeys work while other windows are focused." if ok
            else f"Hotkeys unavailable: {err}",
            text_color=C.TEXT_MUTED if ok else C.DANGER,
        )

    def _capture_hotkey(self, which: str):
        if self._capture:
            return
        self.hotkeys.stop()  # so the old hotkey doesn't fire while we listen
        chip = {"start": self.chip_start, "stop": self.chip_stop, "key": self.chip_key}[which]
        chip.configure(text="Press keys…", text_color=C.ACCENT)
        for btn in (self.btn_set_start, self.btn_set_stop, self.btn_set_key):
            btn.configure(state="disabled")

        def done(value: Optional[str]):
            self.after(0, lambda: self._apply_hotkey(which, value))

        self._capture = HotkeyCapture(done)
        self.after(8000, lambda: self._capture and self._capture.cancel())

    def _apply_hotkey(self, which: str, value: Optional[str]):
        self._capture = None
        if value:
            if which == "start":
                self.hk_start = value
            elif which == "stop":
                self.hk_stop = value
            else:
                self.key_combo = value
        for btn in (self.btn_set_start, self.btn_set_stop, self.btn_set_key):
            btn.configure(state="normal")
        for chip in (self.chip_start, self.chip_stop, self.chip_key):
            chip.configure(text_color=C.CYAN)
        self._rebind_hotkeys()
        self.refresh()
        self._save()

    # ---------------------------------------------------------------- settings
    def _save(self):
        save_config(self._current_config())

    def _reset(self):
        d = Config()
        self.v_hours.set(d.hours); self.v_mins.set(d.minutes); self.v_secs.set(d.seconds)
        self.v_ms.set(d.millis); self.v_jit_on.set(d.jitter_enabled); self.v_jit.set(d.jitter_ms)
        self.v_btn.set(d.button); self.v_type.set(d.click_type); self.v_hold.set(d.hold_ms)
        self.v_send.set(d.send_mode); self.key_combo = d.key_combo
        self.v_repeat_mode.set(d.repeat_mode); self.v_repeat_n.set(d.repeat_count)
        self.v_pos_mode.set(d.position_mode); self.v_x.set(d.pos_x); self.v_y.set(d.pos_y)
        self.v_thresh.set(d.threshold)
        self.hk_start, self.hk_stop = d.hotkey_start, d.hotkey_stop
        self._rebind_hotkeys()
        self.refresh()
        self._save()

    # ---------------------------------------------------------------- polling
    def _apply_running(self, running: bool):
        self._was_running = running
        self.title(f"{'Running' if running else 'Stopped'} — Nebula Auto Clicker")
        self.pill.configure(
            text="  Running  " if running else "  Stopped  ",
            text_color=C.CYAN if running else C.TEXT_MUTED,
            fg_color=C.SURFACE_ALT if running else C.SURFACE,
        )
        self.dot.configure(text_color=C.SUCCESS if running else C.TEXT_MUTED)
        self.refresh()

    def _poll(self):
        # The worker can click faster than Tk can redraw, so read its state on a timer
        # instead of letting it push an update per click.
        running = self.engine.running
        if running != self._was_running:
            self._apply_running(running)

        msg = self.engine.notice or ("Clicking" if running else "Stopped")
        self.lbl_status.configure(
            text=msg, text_color=C.DANGER if msg.startswith("Stopped:") else C.TEXT_DIM
        )
        n = self.engine.count
        self.lbl_count.configure(text=f"{n:,} click" + ("" if n == 1 else "s"))
        self.after(120, self._poll)

    # ---------------------------------------------------------------- responsive scaling
    def _on_root_configure(self, event):
        # Fires on every resize pixel; debounce so we rescale once the drag settles
        # rather than tearing down every CTk widget on each intermediate frame.
        if event.widget is not self:
            return
        if self._resize_job is not None:
            self.after_cancel(self._resize_job)
        self._resize_job = self.after(120, self._apply_scale_for_size)

    def _apply_scale_for_size(self):
        self._resize_job = None
        width = self.winfo_width()
        scale = max(MIN_SCALE, min(1.0, width / REF_WIDTH))
        scale = round(scale, 2)
        if abs(scale - self._scale) < 0.02:
            return
        self._scale = scale
        ctk.set_widget_scaling(scale)
        self.update_idletasks()

    def _on_close(self):
        self.engine.stop()
        self.hotkeys.stop()
        if self._capture:
            self._capture.cancel()
        self._save()
        self.destroy()


def main():
    ctk.set_appearance_mode("dark")
    App().mainloop()


if __name__ == "__main__":
    main()
