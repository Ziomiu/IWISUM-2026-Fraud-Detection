from sklearn.metrics import roc_auc_score, average_precision_score

from src.datasets.fraud_ecommerce import FraudEcommerceDataset
from src.preprocessing.features import FraudEcommercePreprocessor
from src.preprocessing.splits import Splitter
from src.preprocessing.fewshot import FewShotSampler

from src.graph_building.transaction_graph import FraudEcommerceGraphBuilder

from src.models.graph_models import GraphRunner
from src.models.tabular_baselines import TabularBaselines
from src.models.supervised_models import SupervisedBaselines


from pyod.models.iforest import IForest
from pyod.models.lof import LOF


def evaluate(y_true, scores):
    return {
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
    }


results = []

df = FraudEcommerceDataset("data/raw").load()

X, y = FraudEcommercePreprocessor().preprocess(df)

splitter = Splitter()
train_mask, val_mask, test_mask = splitter.split(X, y)

X_train, y_train = X[train_mask], y[train_mask]
X_test, y_test = X[test_mask], y[test_mask]

sampler = FewShotSampler()

fewshot_levels = [0.01, 0.05, 0.1, 0.2, 0.5, 0.9]

print("\n--- TABULAR MODELS ---")
tab = TabularBaselines()
tab_models = tab.get_models()

X_train_normal = X_train[y_train == 0]

for name, model in tab_models.items():
    model.fit(X_train_normal)
    scores = model.decision_function(X_test)

    metrics = evaluate(y_test, scores)

    results.append({
        "model": name,
        "type": "tabular_oneclass",
        **metrics
    })

    print(name, metrics)

print("\n--- GRAPH MODELS ---")

graph_builder = FraudEcommerceGraphBuilder()

graph_runner = GraphRunner()

graph_data = graph_builder.build(
    df=df,
    X=X,
    y=y,
    train_mask=train_mask,
    val_mask=val_mask,
    test_mask=test_mask
)

graph_models = graph_runner.get_models()

for name, model in graph_models.items():
    scores = graph_runner.fit_predict(model, graph_data)

    test_scores = scores[test_mask]

    metrics = evaluate(y_test, test_scores)

    results.append({
        "model": name,
        "type": "graph_full",
        **metrics
    })

    print(name, metrics)

print("\n--- FEW-SHOT ---")

for frac in fewshot_levels:
    print(f"\nFew-shot level: {frac}")

    few_mask = sampler.create_mask(
        y=y,
        train_mask=train_mask,
        anomaly_fraction=frac
    )

    X_fs = X[few_mask]
    y_fs = y[few_mask]

    fs_model = IForest(contamination=0.05)
    fs_model.fit(X_fs)

    scores = fs_model.decision_function(X_test)

    metrics = evaluate(y_test, scores)

    results.append({
        "model": "iforest",
        "type": f"fewshot_{frac}",
        **metrics
    })

    print("tabular fewshot", metrics)

supervised_models = SupervisedBaselines().get_models()
print("\n--- FULL SUPERVISED ---")

for name, model in supervised_models.items():
    model.fit(X_train, y_train)

    scores = model.predict_proba(X_test)[:, 1]

    metrics = evaluate(y_test, scores)

    results.append({
        "model": name,
        "type": "supervised_full",
        **metrics
    })

    print(name, metrics)
