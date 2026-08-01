from __future__ import annotations


class MenuNavigation:
    def __init__(self, total_items: int):
        self.total_items = total_items
        self.selected_index = 0

    def move(self, offset: int) -> None:
        if self.total_items <= 0:
            return
        self.selected_index = (self.selected_index + offset) % self.total_items
