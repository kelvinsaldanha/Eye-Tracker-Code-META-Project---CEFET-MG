from __future__ import annotations

from dataclasses import dataclass

from eye_tracker.face_data import FaceData, GestureEvent
from eye_tracker.settings import DEFAULT_SETTINGS, settings

from .navigation import MenuNavigation
from .overlay import MenuOverlay


@dataclass(frozen=True, slots=True)
class MenuItem:
    category: str
    label: str
    action: str

    @property
    def display_label(self) -> str:
        return f"{self.category}: {self.label}"


class MenuController:
    def __init__(self):
        self.items = self._build_items()
        self.is_open = False
        self.navigation = MenuNavigation(len(self.items))
        self.overlay = MenuOverlay([item.display_label for item in self.items])
        self.last_message = ""
        self.last_action = ""

    def process(self, face: FaceData | None) -> str | None:
        if face is None:
            return None
        for event in face.gestures:
            if event == GestureEvent.MENU_TOGGLE:
                self.toggle()
            elif self.is_open and event == GestureEvent.SCROLL_DOWN:
                self.navigation.move(1)
            elif self.is_open and event == GestureEvent.SCROLL_UP:
                self.navigation.move(-1)
            elif self.is_open and event in (GestureEvent.LEFT_CLICK, GestureEvent.DOUBLE_CLICK):
                return self.activate_selected()
        return None

    def toggle(self) -> None:
        self.is_open = not self.is_open
        self.last_message = "Menu aberto" if self.is_open else "Menu fechado"

    def draw(self, frame):
        if not self.is_open:
            return frame
        return self.overlay.draw(frame, self.navigation.selected_index)

    def activate_selected(self) -> str:
        if not self.items:
            return ""
        item = self.items[self.navigation.selected_index]
        if item.action == "close_menu":
            self.toggle()
        else:
            self._apply_local_action(item.action)
            self.last_message = item.display_label
        self.last_action = item.action
        return item.action

    def _apply_local_action(self, action: str) -> None:
        if action == "toggle_click":
            settings.toggle("gestures", "click_enabled")
        elif action == "toggle_drag":
            settings.toggle("gestures", "drag_enabled")
        elif action == "toggle_eyebrow":
            settings.toggle("gestures", "eyebrow_enabled")
        elif action == "cursor_speed":
            current = float(settings.get("cursor", "speed", default=1.0))
            settings.set("cursor", "speed", value=round(min(3.0, current + 0.1), 2))
        elif action == "cursor_smoothing":
            current = float(settings.get("cursor", "smoothing", default=0.22))
            settings.set("cursor", "smoothing", value=round(min(0.90, current + 0.05), 2))
        elif action == "cursor_dead_zone":
            current = int(settings.get("cursor", "dead_zone_px", default=3))
            settings.set("cursor", "dead_zone_px", value=min(30, current + 1))
        elif action == "cursor_acceleration":
            current = float(settings.get("cursor", "acceleration", default=1.0))
            settings.set("cursor", "acceleration", value=round(min(3.0, current + 0.1), 2))
        elif action == "camera_resolution":
            width = int(settings.get("camera", "width", default=1280))
            next_size = (640, 480) if width >= 1280 else (1280, 720)
            settings.set("camera", "width", value=next_size[0])
            settings.set("camera", "height", value=next_size[1])
        elif action == "camera_fps":
            current = int(settings.get("camera", "fps", default=30))
            settings.set("camera", "fps", value=60 if current < 60 else 30)
        elif action == "camera_brightness":
            current = int(settings.get("camera", "brightness", default=-1))
            settings.set("camera", "brightness", value=0 if current < 0 else min(100, current + 10))
        elif action == "camera_exposure":
            current = int(settings.get("camera", "exposure", default=-1))
            settings.set("camera", "exposure", value=0 if current < 0 else min(100, current + 10))
        elif action == "toggle_hud":
            settings.toggle("interface", "hud")
        elif action == "toggle_landmarks":
            settings.toggle("interface", "landmarks")
        elif action == "toggle_fps":
            settings.toggle("interface", "fps")
        elif action == "toggle_confidence":
            settings.toggle("interface", "confidence")
        elif action == "toggle_head_pose":
            settings.toggle("interface", "head_pose")
        elif action == "save_settings":
            settings.save()
        elif action == "restore_defaults":
            import copy

            settings.data = copy.deepcopy(DEFAULT_SETTINGS)
        else:
            return

    @staticmethod
    def _build_items() -> list[MenuItem]:
        return [
            MenuItem("Geral", "Iniciar rastreamento", "tracking_start"),
            MenuItem("Geral", "Parar", "tracking_stop"),
            MenuItem("Geral", "Calibrar", "calibrate"),
            MenuItem("Geral", "Recalibrar", "recalibrate"),
            MenuItem("Gestos", "Clique on/off", "toggle_click"),
            MenuItem("Gestos", "Arrastar on/off", "toggle_drag"),
            MenuItem("Gestos", "Sobrancelha on/off", "toggle_eyebrow"),
            MenuItem("Gestos", "Configurar tempos", "configure_gesture_times"),
            MenuItem("Cursor", "Velocidade", "cursor_speed"),
            MenuItem("Cursor", "Suavizacao", "cursor_smoothing"),
            MenuItem("Cursor", "Dead zone", "cursor_dead_zone"),
            MenuItem("Cursor", "Aceleracao", "cursor_acceleration"),
            MenuItem("Camera", "Resolucao", "camera_resolution"),
            MenuItem("Camera", "FPS", "camera_fps"),
            MenuItem("Camera", "Brilho", "camera_brightness"),
            MenuItem("Camera", "Exposicao", "camera_exposure"),
            MenuItem("Interface", "HUD", "toggle_hud"),
            MenuItem("Interface", "Landmarks", "toggle_landmarks"),
            MenuItem("Interface", "FPS", "toggle_fps"),
            MenuItem("Interface", "Confianca", "toggle_confidence"),
            MenuItem("Interface", "Head pose", "toggle_head_pose"),
            MenuItem("Perfil", "Salvar config", "save_settings"),
            MenuItem("Perfil", "Carregar perfil", "load_profile"),
            MenuItem("Perfil", "Restaurar padrao", "restore_defaults"),
            MenuItem("Geral", "Fechar menu", "close_menu"),
        ]
