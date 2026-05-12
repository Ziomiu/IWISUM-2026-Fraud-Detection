import numpy as np
from sklearn.model_selection import train_test_split

class Splitter:

    def split(self, X, y):

        idx = np.arange(len(y))

        train_idx, test_idx = train_test_split(
            idx,
            test_size=0.2,
            stratify=y,
            random_state=42
        )

        train_idx, val_idx = train_test_split(
            train_idx,
            test_size=0.1,
            stratify=y[train_idx],
            random_state=42
        )

        def mask(i):
            m = np.zeros(len(y), dtype=bool)
            m[i] = True
            return m

        return mask(train_idx), mask(val_idx), mask(test_idx)