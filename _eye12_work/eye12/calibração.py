"""
calibration.py
--------------

Sistema de calibração do EyeTracking.

Responsabilidades
-----------------

• Gerar pontos da tela
• Coletar amostras
• Verificar estabilidade
• Treinar mapeamento
• Converter olhar em pixels
"""

from __future__ import annotations

import pickle
import numpy as np

from config.settings import settings

    class Calibration:

        def __init__(self):

            self.grid = settings.get(
                "calibration",
                "grid_size"
            )

            self.margin = settings.get(
                "calibration",
                "margin"
            )

            self.points = []

            self.samples = []

            self.model = None

            self.current = 0

            self.create_grid()
            def create_grid(self):

        self.points.clear()

        g = self.grid

        margin = self.margin

        xs = np.linspace(

            margin,

            1-margin,

            g

        )

        ys = np.linspace(

            margin,

            1-margin,

            g

        )

        for y in ys:

            for x in xs:

                self.points.append(

                    np.array([x,y])

                )
        ##ponto atu'al de calibração
        def current_target(self):

             return self.points[self.current]     
        ##próximo ponto de calibração     
        def next_point(self):

            self.current += 1

            return self.current < len(self.points)   
        def add_sample(

            self,

            gaze

         ):

            self.samples.append(gaze)
        def is_stable(self):

        minimum = settings.get(

            "calibration",

            "stability_min_frames"

         )

            if len(self.samples) < minimum:

                return False

            data = np.array(

                self.samples[-minimum:]

            )

            std = np.std(

                data,

                axis=0

            )

            limit = settings.get(

                "calibration",

                "stability_std_threshold"

            )

            return np.all(std < limit)    
        ##finalizar ponto
        def finish_point(self):

    samples = np.array(

        self.samples

    )

    mean = np.mean(

        samples,

        axis=0

    )

    target = self.current_target()

    return mean,target
    def train(self):

    self.model = {

        "points":self.points

    }
    def predict(

    self,

    point

):

    if self.model is None:

        return point

    return point
    def save(

    self,

    filename="calibration.pkl"

):

    with open(

        filename,

        "wb"

    ) as f:

        pickle.dump(

            self.model,

            f

        )
    def load(

    self,

    filename="calibration.pkl"

):

    with open(

        filename,

        "rb"

    ) as f:

        self.model = pickle.load(f)
    