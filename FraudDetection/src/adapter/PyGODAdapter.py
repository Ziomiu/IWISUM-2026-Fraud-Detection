from pyclad.models.model import Model
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data


class PyGODAdapter(Model):
    def __init__(self, model, model_name: str, graph_builder=None, columns=None):
        self._model = model
        self._model_name = model_name
        self.graph_builder = graph_builder or self._default_graph_builder
        self._columns = columns

    def _to_dataframe(self, data) -> pd.DataFrame:
        if isinstance(data, pd.DataFrame):
            return data
        if self._columns is not None:
            return pd.DataFrame(data, columns=self._columns)
        return pd.DataFrame(data)

    @staticmethod
    def _default_graph_builder(data: np.ndarray) -> Data:
        edge_index = np.array([[i, i] for i in range(len(data))]).T
        x = torch.FloatTensor(data).contiguous()
        edge_index_tensor = torch.LongTensor(edge_index).contiguous()
        return Data(x=x, edge_index=edge_index_tensor)

    def fit(self, data) -> None:
        df = self._to_dataframe(data)
        pyg_data = self.graph_builder(df)
        self._model.fit(pyg_data)

    def predict(self, data) -> tuple[np.ndarray, np.ndarray]:
        df = self._to_dataframe(data)
        pyg_data = self.graph_builder(df)
        labels = self._model.predict(pyg_data)
        scores = self._model.decision_function(pyg_data)
        return labels, scores

    def name(self) -> str:
        return self._model_name

    def additional_info(self):
        return self._model.get_params()