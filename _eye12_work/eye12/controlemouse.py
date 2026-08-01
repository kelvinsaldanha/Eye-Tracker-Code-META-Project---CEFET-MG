"""
controller.py
-------------

Controlador do cursor.

Responsabilidades
-----------------

• Converter coordenadas em pixels
• Suavizar movimentos
• Aplicar dead zone
• Limitar velocidade
• Enviar comandos ao sistema

Não conhece visão computacional.
"""

from __future__ import annotations

import math

import pyautogui

from config.settings import settings


pyautogui.FAILSAFE = False

    class MouseController:

        def __init__(self):

            self.screen_width, self.screen_height = pyautogui.size()

            self.prev_x = self.screen_width / 2

            self.prev_y = self.screen_height / 2
        def normalize(self, x, y):

            return (

                x * self.screen_width,

                y * self.screen_height

            )
        def dead_zone(self, x, y):

            dx = x - self.prev_x

            dy = y - self.prev_y

            d = math.hypot(dx, dy)

            minimum = settings.get(

                "cursor",

                "dead_zone_min"

            )

            if d < minimum:

                return self.prev_x, self.prev_y

            return x, y    
        def adaptive_alpha(self, distance):

            if distance < 15:

                return settings.get(

                    "cursor",

                    "adaptive_alpha_min"

                )

            if distance < 60:

                return settings.get(

                    "cursor",

                    "adaptive_alpha_mid"

                )

            return settings.get(

                "cursor",

                "adaptive_alpha_max"

            )    
        def smooth(self, x, y):

            dx = x - self.prev_x

            dy = y - self.prev_y

            distance = math.hypot(dx, dy)

            alpha = self.adaptive_alpha(distance)

            sx = (

                alpha * x +

                (1-alpha) * self.prev_x

            )

            sy = (

                alpha * y +

                (1-alpha) * self.prev_y

            )

            return sx, sy    
        def velocity_limit(self, x, y):

            maximum = settings.get(

                "cursor",

                "fast_speed"

            )

            dx = x - self.prev_x

            dy = y - self.prev_y

            d = math.hypot(dx, dy)

            if d <= maximum:

                return x, y

            scale = maximum / d

            return (

                self.prev_x + dx * scale,

                self.prev_y + dy * scale

            )    
        def predict(self, x, y):

             return x, y    
        def move(self, x, y):

            pyautogui.moveTo(

                int(x),

                int(y),

                _pause=False

            )

            self.prev_x = x

            self.prev_y = y     
        def process(self, face):

            if face.confidence.overall < 0.45:

                return

            x, y = self.normalize(

                face.screen.x,

                face.screen.y

            )

            x, y = self.dead_zone(x, y)

            x, y = self.smooth(x, y)

            x, y = self.velocity_limit(x, y)

            x, y = self.predict(x, y)

            self.move(x, y)    
            