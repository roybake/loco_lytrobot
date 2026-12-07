import math

import mujoco
import numpy as np


class VelocityPanel:
    """Mouse controls in window coordinates; drawing uses framebuffer coordinates."""

    def __init__(self, drive, speed_range, angle_range=(-90.0, 90.0)):
        self.drive = drive
        self.speed_range = speed_range
        self.angle_range = angle_range
        self.angle = 0
        self.running = False
        self.active = None
        self.captured = False

    def resize(self, width, height):
        self.width, self.height = width, height
        self.left = max(24, (width - 1040) / 2)
        self.bottom = 24
        self.panel_width = width - 2 * self.left
        self.card_width = (self.panel_width - 52) / 2

    def contains(self, x, y):
        y = self.height - y
        return (
            self.left <= x <= self.left + self.panel_width
            and self.bottom <= y <= self.bottom + 206
        )

    def track(self, index):
        x = self.left + 36 + index * (self.card_width + 12)
        return x, self.bottom + 83, self.card_width - 32

    def cancel(self):
        self.active = None
        self.captured = False

    def mouse_button(self, x, y, pressed):
        if not pressed:
            self.cancel()
            return
        self.captured = self.contains(x, y)
        if not self.captured:
            return
        for index in range(2):
            left, bottom, width = self.track(index)
            if (
                left - 12 <= x <= left + width + 12
                and abs(self.height - y - bottom) <= 18
            ):
                self.active = index
                self.move(x, y)
                break

    def move(self, x, y):
        if self.active is not None:
            left, _, width = self.track(self.active)
            fraction = float(np.clip((x - left) / width, 0, 1))
            if self.active == 0:
                low, high = self.speed_range
                self.drive.walk_speed = low + fraction * (high - low)
            else:
                low, high = self.angle_range
                self.angle = high - (high - low) * fraction
            self.running = True
        return self.captured

    def draw(self, viewport, context, command_speed, ground_speed):
        sx, sy = viewport.width / self.width, viewport.height / self.height
        ink = (0.89, 0.93, 0.98)
        muted = (0.53, 0.61, 0.72)
        background = (0.035, 0.051, 0.078)
        card = (0.065, 0.086, 0.12)
        track_color = (0.15, 0.19, 0.25)

        def rect(x, y, width, height, color):
            area = mujoco.MjrRect(
                round(x * sx),
                round(y * sy),
                max(1, round(width * sx)),
                max(1, round(height * sy)),
            )
            mujoco.mjr_rectangle(area, *color, 1)

        def rounded(x, y, width, height, radius, color):
            rect(x + radius, y, width - 2 * radius, height, color)
            rect(x, y + radius, width, height - 2 * radius, color)
            for step in range(radius):
                inset = radius - math.sqrt(radius**2 - (radius - step - 0.5) ** 2)
                rect(x + inset, y + step, width - 2 * inset, 1, color)
                rect(x + inset, y + height - step - 1, width - 2 * inset, 1, color)

        def text(x, y, value, color=ink, fill=background, align="left"):
            # Explicit text rectangles also restore the viewport after shape drawing.
            width = sum(context.charWidth[ord(char)] for char in value)
            if align == "right":
                x -= (width + 2) / sx
            area = mujoco.MjrRect(
                round(x * sx), round(y * sy), int(width) + 2, context.charHeight + 2
            )
            mujoco.mjr_label(
                area, mujoco.mjtFont.mjFONT_NORMAL, value, *fill, 1, *color, context
            )

        x, y = self.left, self.bottom
        rounded(x, y - 3, self.panel_width, 206, 14, (0.015, 0.023, 0.039))
        rounded(x, y, self.panel_width, 206, 14, background)
        rect(x + 22, y + 174, 4, 13, (0.22, 0.83, 0.70))
        text(x + 36, y + 174, "MOTION CONTROL")
        text(
            x + self.panel_width - 20,
            y + 174,
            "Drag to drive   /   SPACE to stop",
            muted,
            align="right",
        )

        for index, (title, unit, color) in enumerate(
            (
                ("FORWARD SPEED", "m/s", (0.22, 0.83, 0.70)),
                ("TURN ANGLE", "deg", (0.98, 0.72, 0.34)),
            )
        ):
            left = x + 20 + index * (self.card_width + 12)
            rounded(left, y + 20, self.card_width, 138, 10, card)
            text(left + 16, y + 130, title, muted, card)
            low, high = self.speed_range
            value_text = (
                f"{self.drive.walk_speed:.2f}" if index == 0 else f"{self.angle:+.1f}"
            )
            text(
                left + self.card_width - 16,
                y + 130,
                f"{value_text} {unit}",
                color,
                card,
                align="right",
            )

            track_x, track_y, width = self.track(index)
            if index == 0:
                fraction = (
                    (self.drive.walk_speed - low) / (high - low) if high > low else 0
                )
            else:
                low, high = self.angle_range
                fraction = (high - self.angle) / (high - low)
            knob = track_x + fraction * width
            rect(track_x, track_y - 3, width, 6, track_color)
            origin = track_x if index == 0 else track_x + high / (high - low) * width
            if knob != origin:
                rect(min(origin, knob), track_y - 3, abs(knob - origin), 6, color)
            if index == 1:
                rect(origin - 1, track_y - 9, 2, 18, muted)
            radius = 10 if self.active == index else 8
            rounded(
                knob - radius, track_y - radius, 2 * radius, 2 * radius, radius, color
            )
            rounded(knob - 3, track_y - 3, 6, 6, 3, background)

            if index == 0:
                text(track_x, y + 102, f"{low:.2f}", muted, card)
                text(
                    track_x + width,
                    y + 102,
                    f"{high:.2f} m/s",
                    muted,
                    card,
                    align="right",
                )
            else:
                low, high = self.angle_range
                text(track_x, y + 102, f"LEFT {high:g}", muted, card)
                text(
                    track_x + width,
                    y + 102,
                    f"RIGHT {abs(low):g}",
                    muted,
                    card,
                    align="right",
                )
            text(
                left + 16,
                y + 39,
                f"Target {command_speed:.2f}   /   Ground {ground_speed:.2f} m/s"
                if index == 0
                else "Drag to select any turn angle",
                muted,
                card,
            )
