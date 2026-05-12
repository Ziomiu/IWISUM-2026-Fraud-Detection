import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder


class FraudEcommercePreprocessor:

    def __init__(self):
        self.encoders = {}
        self.imputer = SimpleImputer(strategy="median")

    def preprocess(self, df):
        df = df.copy()

        y = df["class"].values.astype(int)

        df["signup_time"] = pd.to_datetime(df["signup_time"])
        df["purchase_time"] = pd.to_datetime(df["purchase_time"])

        df["time_diff"] = (df["purchase_time"] - df["signup_time"]).dt.total_seconds()

        df = df.drop(columns=["signup_time", "purchase_time"])

        drop_cols = ["class"]

        X = df.drop(columns=drop_cols)

        cat_cols = X.select_dtypes(include=["object"]).columns

        for col in cat_cols:
            X[col] = X[col].astype(str).fillna("missing")
            enc = LabelEncoder()
            X[col] = enc.fit_transform(X[col])
            self.encoders[col] = enc

        X = self.imputer.fit_transform(X)

        return X.astype(np.float32), y
