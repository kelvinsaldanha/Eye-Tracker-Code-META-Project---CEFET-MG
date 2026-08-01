"""
events.py
"""

from enum import Enum


class GestureEvent(Enum):

    NONE = 0

    LEFT_CLICK = 1

    RIGHT_CLICK = 2

    DOUBLE_CLICK = 3

    DRAG_START = 4

    DRAG_STOP = 5

    PAUSE = 6

    PRECISION_MODE = 7

    SCROLL_MODE = 8
"""
manager.py
"""

from gestures.blink import BlinkDetector

from gestures.drag import DragDetector

from gestures.wink import WinkDetector

from gestures.eyebrow import EyebrowDetector

from gestures.events import GestureEvent


class GestureManager:

    def __init__(self):

        self.blink = BlinkDetector()

        self.drag = DragDetector()

        self.wink = WinkDetector()

        self.eyebrow = EyebrowDetector()
    ##processo:
    def process(self, face):

        events = []

        event = self.blink.process(face)

        if event:

            events.append(event)

        event = self.drag.process(face)

        if event:

            events.append(event)

        event = self.wink.process(face)

        if event:

            events.append(event)

        event = self.eyebrow.process(face)

        if event:

            events.append(event)

        return events       
class BlinkDetector:

    def __init__(self):

        self.frames = 0

        self.threshold = 0.20
    def process(self, face):

        ear = (

            face.left_eye.ear +

            face.right_eye.ear

        ) / 2

        if ear < self.threshold:

            self.frames += 1

            return None

        if self.frames > 3:

            self.frames = 0

            return GestureEvent.LEFT_CLICK

        self.frames = 0

        return None             
class DragDetector:

    def __init__(self):

        self.dragging = False

        self.frames = 0    
    def process(self, face):

        if face.left_eye.is_closed and face.right_eye.is_closed:

            self.frames += 1

        else:

            self.frames = 0

            if self.dragging:

                self.dragging = False

                return GestureEvent.DRAG_STOP

        if self.frames > 20:

            if not self.dragging:

                self.dragging = True

                return GestureEvent.DRAG_START

        return None    
    def process(self, face):

        left = face.left_eye.is_closed

        right = face.right_eye.is_closed

        if left and not right:

            return GestureEvent.LEFT_CLICK

        if right and not left:

            return GestureEvent.RIGHT_CLICK

        return None
    def process(self, face):

        if face.eyebrow.raised:

            return GestureEvent.PRECISION_MODE

        return None    
     for event in events:

        if event == GestureEvent.LEFT_CLICK:

            pyautogui.click()

        elif event == GestureEvent.RIGHT_CLICK:

            pyautogui.rightClick()

        elif event == GestureEvent.DRAG_START:

            pyautogui.mouseDown()

        elif event == GestureEvent.DRAG_STOP:

            pyautogui.mouseUp()    