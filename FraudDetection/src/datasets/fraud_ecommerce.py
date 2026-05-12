import pandas as pd
from pathlib import Path

class FraudEcommerceDataset:

    def __init__(self, root):
        self.root = Path(root)

    def load(self):
        df = pd.read_csv(self.root / "fraud_data.csv")

        df.columns = [c.strip() for c in df.columns]

        return df