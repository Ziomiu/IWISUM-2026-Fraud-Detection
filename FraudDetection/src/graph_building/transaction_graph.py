import torch
import pandas as pd
from torch_geometric.data import Data


class FraudEcommerceGraphBuilder:

    def __init__(self):
        self.keys = [
            "user_id",
            "device_id",
            "ip_address",
        ]

    def build(self, df, X, y, train_mask, val_mask, test_mask):

        edge_set = set()

        n = len(df)

        for col in self.keys:

            if col not in df.columns:
                continue

            groups = df.groupby(col).indices

            for _, idxs in groups.items():

                idxs = list(idxs)

                # connect only first K neighbors
                for i in range(len(idxs)):
                    for j in range(i+1,  len(idxs)):

                        a, b = idxs[i], idxs[j]

                        edge_set.add((a, b))
                        edge_set.add((b, a))

        print(len(edge_set))
        edge_index = torch.tensor(list(edge_set)).t().contiguous()

        data = Data(
            x=torch.tensor(X),
            edge_index=edge_index,
            y=torch.tensor(y)
        )

        data.train_mask = torch.tensor(train_mask)
        data.val_mask = torch.tensor(val_mask)
        data.test_mask = torch.tensor(test_mask)

        return data