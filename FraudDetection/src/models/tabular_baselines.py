from pyod.models.iforest import IForest
from pyod.models.lof import LOF
from pyod.models.ocsvm import OCSVM
from pyod.models.ecod import ECOD


class TabularBaselines:

    def get_models(self):

        return {
            "iforest": IForest(
                contamination=0.05,
                random_state=42,
                verbose=1,
            ),

            "lof": LOF(
                contamination=0.05,
            ),

            # "ocsvm": OCSVM(
            #     contamination=0.05,
            #     verbose=1
            # ),
            #
            # "ecod": ECOD(),
        }