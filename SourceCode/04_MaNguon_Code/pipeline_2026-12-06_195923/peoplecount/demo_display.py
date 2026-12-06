import cv2
import numpy as np


class Display:
    width = 1200
    content_height = 720
    header_height = 88
    height = content_height + header_height
    font = cv2.FONT_HERSHEY_SIMPLEX
    white = (247, 247, 240)
    yellow = (0, 216, 255)
    red = (80, 91, 255)

    def __init__(self, width, height):
        ratio = min(self.width / width, self.content_height / height)
        self.scaled_width = max(1, round(width * ratio))
        self.scaled_height = max(1, round(height * ratio))
        self.sx = self.scaled_width / width
        self.sy = self.scaled_height / height
        self.left = (self.width - self.scaled_width) // 2
        self.top = self.header_height + (self.content_height - self.scaled_height) // 2
        self.interpolation = cv2.INTER_LINEAR if ratio >= 1 else cv2.INTER_AREA

    def point(self, x, y):
        edge = 2**30
        return (
            round(min(edge, max(-edge, self.left + x * self.sx))),
            round(min(edge, max(-edge, self.top + y * self.sy))),
        )

    def frame(self, image):
        canvas = np.full((self.height, self.width, 3), (28, 32, 33), dtype=np.uint8)
        canvas[:self.header_height] = (55, 39, 20)
        canvas[self.top:self.top + self.scaled_height, self.left:self.left + self.scaled_width] = cv2.resize(
            image, (self.scaled_width, self.scaled_height), interpolation=self.interpolation,
        )
        return canvas

    def text(self, canvas, label, x, y, size=0.66, color=None, thickness=1):
        cv2.putText(canvas, label, (x, y), self.font, size, color or self.white, thickness, cv2.LINE_AA)

    def line(self, canvas, line):
        a, b = self.point(*line.a), self.point(*line.b)
        bounds = (self.left, self.top, self.scaled_width, self.scaled_height)
        visible, p, q = cv2.clipLine(bounds, a, b)
        if not visible:
            return
        cv2.line(canvas, p, q, self.red, 3, cv2.LINE_AA)
        dx, dy = b[0] - a[0], b[1] - a[1]
        norm = np.hypot(dx, dy)
        if not norm or self.scaled_width < 72 or self.scaled_height < 28:
            return
        nx, ny = -dy / norm * line.in_side_sign, dx / norm * line.in_side_sign
        x = max(self.left + 2, min(self.left + self.scaled_width - 70, round((p[0] + q[0]) / 2 + nx * 35)))
        y = max(self.top + 22, min(self.top + self.scaled_height - 3, round((p[1] + q[1]) / 2 + ny * 35)))
        cv2.rectangle(canvas, (x - 2, y - 21), (x + 65, y + 2), (15, 20, 24), -1)
        self.text(canvas, 'inside', x, y - 4, color=self.red, thickness=2)

    def track(self, canvas, row):
        x1, y1 = self.point(*row[2:4])
        x2, y2 = self.point(*row[4:6])
        x1, x2 = max(self.left, x1), min(self.left + self.scaled_width - 1, x2)
        y1, y2 = max(self.top, y1), min(self.top + self.scaled_height - 1, y2)
        if x1 >= x2 or y1 >= y2:
            return
        cv2.rectangle(canvas, (x1, y1), (x2, y2), self.yellow, 2, cv2.LINE_AA)
        label = f'#{int(row[1])}'
        (text_width, text_height), _ = cv2.getTextSize(label, self.font, 0.65, 2)
        tag_width, tag_height = text_width + 10, text_height + 8
        x = min(x1, self.width - tag_width - 1)
        y = max(self.header_height, min(y1 - tag_height, self.height - tag_height - 1))
        cv2.rectangle(canvas, (x, y), (x + tag_width, y + tag_height), self.yellow, -1)
        self.text(canvas, label, x + 5, y + text_height + 3, 0.65, (10, 18, 20), 2)

    def result(self, img, rows, line, ins, outs, inside, configuration, fps):
        canvas = self.frame(img)
        for row in rows:
            self.track(canvas, row)
        self.line(canvas, line)
        self.text(canvas, f'IN {ins}     OUT {outs}     NET {ins - outs:+d}', 25, 36, 0.92, thickness=2)
        self.text(canvas, f'Visible {len(rows)}    Estimated inside* {inside}', 25, 69, 0.65)
        self.text(canvas, configuration, 730, 36, 0.73, thickness=2)
        self.text(canvas, f'{fps} FPS    * Demo estimate only', 730, 69, 0.62)
        return canvas
