from __future__ import annotations

import cv2


class MenuTile:
    def __init__(self, label: str):
        self.label = label

    def draw(self, frame, rect: tuple[int, int, int, int], selected: bool = False) -> None:
        x, y, w, h = rect
        color = (50, 170, 240) if selected else (80, 80, 80)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        font_scale = 0.52
        max_width = max(30, w - 28)
        label = self._fit_label(self.label, max_width, font_scale)
        cv2.putText(frame, label, (x + 14, y + h // 2 + 7), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (245, 245, 245), 1, cv2.LINE_AA)

    @staticmethod
    def _fit_label(label: str, max_width: int, font_scale: float) -> str:
        size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0]
        if size[0] <= max_width:
            return label
        ellipsis = "..."
        text = label
        while text:
            candidate = text.rstrip() + ellipsis
            size = cv2.getTextSize(candidate, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0]
            if size[0] <= max_width:
                return candidate
            text = text[:-1]
        return ellipsis
