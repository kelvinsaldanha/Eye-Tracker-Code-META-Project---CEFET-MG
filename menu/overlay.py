from __future__ import annotations

import cv2
import numpy as np

from .widgets import MenuTile


class MenuOverlay:
    def __init__(self, labels: list[str]):
        self.tiles = [MenuTile(label) for label in labels]

    def draw(self, frame, selected_index: int = 0):
        output = frame.copy()
        h, w = output.shape[:2]
        panel_w = min(760, int(w * 0.72))
        panel_h = min(390, int(h * 0.58))
        x0 = (w - panel_w) // 2
        y0 = (h - panel_h) // 2
        overlay = output.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (20, 20, 20), -1)
        output = cv2.addWeighted(overlay, 0.62, output, 0.38, 0)
        cv2.rectangle(output, (x0, y0), (x0 + panel_w, y0 + panel_h), (210, 210, 210), 2)
        cv2.putText(output, "Menu", (x0 + 24, y0 + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA)
        cols = 2
        gap = 14
        tile_w = (panel_w - gap * (cols + 1)) // cols
        tile_h = 58
        start_y = y0 + 70
        rows = max(1, (panel_h - 84) // (tile_h + gap))
        page_size = rows * cols
        page_start = (selected_index // page_size) * page_size
        visible_tiles = self.tiles[page_start : page_start + page_size]
        for offset, tile in enumerate(visible_tiles):
            index = page_start + offset
            row = offset // cols
            col = index % cols
            rect = (x0 + gap + col * (tile_w + gap), start_y + row * (tile_h + gap), tile_w, tile_h)
            tile.draw(output, rect, selected_index == index)
        if len(self.tiles) > page_size:
            page = page_start // page_size + 1
            total_pages = (len(self.tiles) + page_size - 1) // page_size
            cv2.putText(output, f"{page}/{total_pages}", (x0 + panel_w - 78, y0 + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (220, 220, 220), 1, cv2.LINE_AA)
        return output
