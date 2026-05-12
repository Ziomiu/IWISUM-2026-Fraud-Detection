import numpy as np


class FewShotSampler:

    def __init__(self, random_state=42):
        self.rng = np.random.default_rng(random_state)

    def create_mask(self, y, train_mask, anomaly_fraction, ):
        normal_idx = np.where((train_mask == True) & (y == 0))[0]

        anomaly_idx = np.where((train_mask == True) & (y == 1))[0]
        n_anomaly = max(1, int(len(anomaly_idx) * anomaly_fraction))
        sampled_anomaly = self.rng.choice(anomaly_idx, size=n_anomaly, replace=False)
        final_mask = np.zeros(len(y), dtype=bool)

        final_mask[normal_idx] = True
        final_mask[sampled_anomaly] = True

        return final_mask
