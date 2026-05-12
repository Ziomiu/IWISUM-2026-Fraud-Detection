from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


class SupervisedBaselines:

    def get_models(self):

        return {

            "xgboost": XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1,
            ),

            "lightgbm": LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                random_state=42,
                n_jobs=-1,
            ),
        }