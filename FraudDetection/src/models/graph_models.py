import numpy as np
import torch

from pygod.detector import CoLA, CONAD


class GraphRunner:

    def __init__(self):
        self.device = 0 if torch.cuda.is_available() else -1

    def get_models(self):

        return {
            "cola": CoLA(epoch=50, gpu=self.device),
            "conad": CONAD(epoch=50, gpu=self.device),
        }

    def fit_predict(self, model, data):

        model.fit(data)

        return model.decision_score_