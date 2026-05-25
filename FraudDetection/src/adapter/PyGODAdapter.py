from pyclad.models.model import Model

import numpy as np
import torch
from torch_geometric.data import Data


class PyGODAdapter(Model):
    def __init__(self, model, model_name: str, graph_builder=None):
        self._model = model
        self._model_name = model_name
        self.graph_builder = graph_builder or self._default_graph_builder

    @staticmethod
    def _default_graph_builder(data: np.ndarray, ) -> Data:
        edge_index = np.array([[i, i] for i in range(len(data))]).T
        x = torch.FloatTensor(data).contiguous()
        edge_index_tensor = torch.LongTensor(edge_index).contiguous()

        return Data(x=x, edge_index=edge_index_tensor)

    def fit(self, data: np.ndarray):
        pyg_data = self.graph_builder(data)
        self._model.fit(pyg_data)

    def predict(self, data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pyg_data = self.graph_builder(data)
        labels = self._model.predict(pyg_data)
        scores = self._model.decision_function(pyg_data)
        return labels, scores

    def name(self) -> str:
        return self._model_name

    def additional_info(self):
        return self._model.get_params()
