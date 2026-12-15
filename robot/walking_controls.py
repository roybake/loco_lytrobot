import glfw
import numpy as np


class VelocityPanel:
    def __init__(self, drive, speed_range, angle_range=None):
        import tkinter as tk

        self.drive = drive
        self.speed_range = speed_range
        self.angle_range = angle_range
        self.angle = 0.0
        self.running = False
        self.closed = False
        self.window = None
        self.keys = {}
        self.root = tk.Tk()
        self.root.title("Walking controls")
        self.root.protocol("WM_DELETE_WINDOW", self.stop)
        self.root.bind("<KeyPress>", self.press)
        self.root.bind("<KeyRelease>", lambda event: self.keys.pop(event.keycode, None))
        self.root.bind("<FocusOut>", lambda event: self.keys.clear())
        self.root.configure(bg="#14191f")
        self.root.resizable(False, False)
        self.scale = max(1.0, self.root.winfo_fpixels("1i") / 96)
        if angle_range is not None:
            from subprocess import check_output
            from PIL import ImageFont

            font_path = check_output(["fc-match", "-f", "%{file}", "sans-serif"], text=True)
            self.font = ImageFont.truetype(font_path, 12 * 4)
            self.speed = tk.DoubleVar(self.root, drive.walk_speed)
            self.turn = tk.DoubleVar(self.root, 0.0)
            self.add_slider("Walking speed", self.speed, *speed_range, 2, "#62e3c0")
            tk.Frame(self.root, bg="#2b333d", height=1).pack(fill="x", padx=round(20 * self.scale))
            self.add_slider("Turn angle", self.turn, *reversed(angle_range), 0, "#ffbc70")

        self.status = tk.Label(self.root, bg="#0e1217", fg="#b4c0ce",
                               font=("sans-serif", -round(12 * self.scale)),
                               wraplength=round(348 * self.scale),
                               padx=round(16 * self.scale), pady=round(12 * self.scale))
        self.status.pack(fill="x")

    def add_slider(self, title, variable, start, end, decimals, accent):
        import tkinter as tk
        from PIL import Image, ImageDraw, ImageTk

        # Draw in logical pixels at 4x, then sample at the display's pixel density.
        def point(x, y):
            return round(4 * x), round(4 * y)

        turning = variable is self.turn
        bg = self.root["bg"]
        base = Image.new("RGB", point(380, 112), bg)
        pen = ImageDraw.Draw(base)
        if turning:
            pen.arc([point(21, 19), point(39, 37)], 60, 330, accent, width=8)
            pen.polygon([point(33, 24), point(41, 27), point(39, 19)], accent)
        else:
            for x in (22, 30):
                pen.line([point(x, 22), point(x + 6, 28), point(x, 34)],
                         accent, width=9, joint="curve")
            pen.text(point(360, 35), "m/s", "#b4c0ce", self.font, anchor="rs")
        pen.text(point(50, 28), title, "#edf2f7", self.font.font_variant(size=16 * 4),
                 anchor="lm")
        value_font = self.font.font_variant(size=23 * 4)

        stop_x, right = 24, 356
        left = 24 if turning else 88
        divider = (stop_x + left) / 2

        def position(number):
            return left + (right - left) * (number - start) / (end - start)

        origin = position(0) if turning else left
        pen.rounded_rectangle([point(left - 3, 59), point(right + 3, 65)], 12, "#36414e")
        divisions = 12 if turning else 20
        for i in range(divisions + 1):
            x = left + (right - left) * i / divisions
            major = i % (divisions // 4) == 0
            pen.line([point(x, 76), point(x, 83 if major else 79)],
                     "#8493a5" if major else "#485463", width=4)

        def label(x, text, anchor="mm", color="#afbdcd"):
            pen.text(point(x, 93), text, color, self.font, anchor=anchor)

        if turning:
            pen.line([point(origin, 75), point(origin, 83)], accent, width=6)
            label(left, f"L  {start:g}°", "lm")
            label(origin, "0°")
            label(right, f"{end:g}°  R", "rm")
        else:
            pen.circle(point(stop_x, 62), 24, outline="#8493a5", width=7)
            label(stop_x, "0")
            pen.line([point(divider, 54), point(divider, 100)], "#36414e", width=4)
            pen.circle(point(left, 62), 20, accent)
            pen.rounded_rectangle([point(left - 21, 84), point(left + 21, 103)], 38, "#20453f")
            label(left, f"{start:.2f}", color=accent)
            label((left + right) / 2, f"{(start + end) / 2:.2f}")
            label(right, f"{end:.2f}", "rm")

        width = round(380 * self.scale)
        split = round(46 * self.scale)
        height = round(112 * self.scale)
        header_image = ImageTk.PhotoImage("RGB", (width, split), master=self.root)
        bar_image = ImageTk.PhotoImage("RGB", (width, height - split), master=self.root)
        tk.Label(self.root, image=header_image, bd=0, highlightthickness=0).pack()
        bar = tk.Label(self.root, image=bar_image, bd=0, highlightthickness=0, cursor="hand2")
        bar.pack()
        hovered = False

        def draw(*_):
            number = variable.get()
            stopped = not turning and number == 0
            x = stop_x if stopped else position(number)
            frame = base.copy()
            ink = ImageDraw.Draw(frame)
            text = f"{number:.{decimals}f}" + ("°" if turning else "")
            ink.text(point(360 if turning else 332, 35), text, accent, value_font, anchor="rs")
            if not stopped:
                ink.line([point(origin, 62), point(x, 62)], accent, width=24)
                ink.circle(point(origin, 62), 12, accent)
            if hovered:
                ink.circle(point(x, 62), 56, "#48382b" if turning else "#20453f")
            ink.circle(point(x, 62), 40, accent, outline=bg, width=7)
            ink.circle(point(x, 62), 15, bg)
            frame = frame.resize((width, height), Image.Resampling.LANCZOS, reducing_gap=2)
            header_image.paste(frame.crop((0, 0, width, split)))
            bar_image.paste(frame.crop((0, split, width, height)))

        def select(event):
            x, y = event.x / self.scale, event.y / self.scale
            if not turning and x < divider:
                number = 0.0
            elif not turning and y >= 38 and x <= left + 21:
                number = start
            else:
                fraction = min(1, max(0, (x - left) / (right - left)))
                number = round(start + fraction * (end - start), decimals)
            if number != variable.get():
                variable.set(number)
            self.drive.walk_speed = self.speed.get()
            self.angle = self.turn.get()
            self.running = self.drive.walk_speed > 0

        def hover(active):
            nonlocal hovered
            hovered = active
            draw()

        variable.trace_add("write", draw)
        bar.bind("<Enter>", lambda _: hover(True))
        bar.bind("<Leave>", lambda _: hover(False))
        bar.bind("<Button-1>", select)
        bar.bind("<B1-Motion>", select)
        draw()

    def stop(self):
        self.closed = True

    def press(self, event):
        if event.keysym == "Escape":
            self.stop()
        self.keys[event.keycode] = event.keysym

    def viewer_key(self, key):
        # MuJoCo calls this on the rendering thread with its GLFW context current.
        self.window = glfw.get_current_context()
        if key == glfw.KEY_ESCAPE:
            self.stop()

    def held(self, name):
        if name in self.keys.values():
            return True
        key = getattr(glfw, "KEY_" + name.upper())
        return bool(self.window) and glfw.get_key(self.window, key) == glfw.PRESS

    def update(self, acceleration, dt):
        held = self.held
        turn = held("Left") - held("Right")
        up, down = held("Up"), held("Down")
        if self.angle_range is None:
            return up, down, turn
        stop = down or held("space")
        if up or turn or stop:
            self.running = False
        if not self.running:
            large = ("Shift_L" in self.keys.values() or "Shift_R" in self.keys.values()
                     or self.held("left_shift") or self.held("right_shift"))
            self.angle = float(np.clip(turn * (90 if large else 45), *self.angle_range))
            if self.turn.get() != self.angle:
                self.turn.set(self.angle)
        change = (held("equal") or "plus" in self.keys.values()) - held("minus")
        if self.drive.walk_speed == 0:
            if change > 0 or ((up or turn) and not stop):
                self.drive.walk_speed = self.speed_range[0]
        else:
            self.drive.walk_speed = float(np.clip(
                self.drive.walk_speed + change * acceleration * dt, *self.speed_range))
        if self.speed.get() != self.drive.walk_speed:
            self.speed.set(self.drive.walk_speed)
        moving = (self.running or up or bool(turn)) and not stop
        return (self.drive.walk_speed, self.angle) if moving else (0.0, 0.0)

    def close(self):
        self.root.destroy()
