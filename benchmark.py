import argparse
import json
from pathlib import Path
from time import perf_counter
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


def read_bank(path):
    if path.suffix == ".zip":
        import io
        with zipfile.ZipFile(path) as outer:
            data = outer.read("bank-additional.zip")
        with zipfile.ZipFile(io.BytesIO(data)) as inner:
            with inner.open("bank-additional/bank-additional-full.csv") as raw:
                return pd.read_csv(raw, sep=";")
    return pd.read_csv(path, sep=";")


def prepare(raw):
    frame = raw.copy()
    labels = frame.pop("y").map({"yes": 1, "no": 0})
    if labels.isna().any():
        raise ValueError("Expected yes/no target labels")
    # Duration is known only after the call and would leak information.
    frame = frame.drop(columns=["duration"]).replace("unknown", np.nan)
    return frame, labels


def ordered_splits(x, y):
    a, b = int(.6 * len(x)), int(.8 * len(x))
    keep = ~x.duplicated()
    partitions = []
    for lo, hi in ((0, a), (a, b), (b, len(x))):
        mask = keep.iloc[lo:hi].to_numpy()
        partitions.append((x.iloc[lo:hi].iloc[mask], y.iloc[lo:hi].iloc[mask]))
    return partitions


def preprocess(x):
    numeric = list(x.select_dtypes(include="number").columns)
    categorical = list(x.columns.difference(numeric))
    return ColumnTransformer([
        ("number", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("category", make_pipeline(SimpleImputer(strategy="constant", fill_value="Unknown"),
                                   OneHotEncoder(handle_unknown="ignore", sparse_output=False)), categorical),
    ])


def models():
    return {
        "logistic": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "sgd_logistic": SGDClassifier(loss="log_loss", max_iter=1000, class_weight="balanced", random_state=17),
        "gaussian_nb": GaussianNB(),
        "knn": KNeighborsClassifier(n_neighbors=35, weights="distance", n_jobs=2),
        "decision_tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=30, random_state=17, class_weight="balanced"),
        "random_forest": RandomForestClassifier(n_estimators=130, min_samples_leaf=8, class_weight="balanced", n_jobs=2, random_state=17),
        "extra_trees": ExtraTreesClassifier(n_estimators=130, min_samples_leaf=8, class_weight="balanced", n_jobs=2, random_state=17),
        "adaboost": AdaBoostClassifier(n_estimators=80, random_state=17),
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=130, min_samples_leaf=40, random_state=17),
    }


def cutoff(y, probabilities):
    precision, recall, thresholds = precision_recall_curve(y, probabilities)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def assess(y, probabilities, threshold):
    tn, fp, fn, tp = map(int, confusion_matrix(y, probabilities >= threshold, labels=[0, 1]).ravel())
    return dict(average_precision=average_precision_score(y, probabilities),
                roc_auc=roc_auc_score(y, probabilities),
                precision=tp / (tp+fp) if tp+fp else 0,
                recall=tp / (tp+fn) if tp+fn else 0,
                f1=2*tp/(2*tp+fp+fn) if tp else 0,
                confusion_matrix=[[tn, fp], [fn, tp]])


def explore(raw, x, y, splits, output):
    # Use only training partition for outcome-linked EDA.
    training, labels = splits[0]
    stats = dict(rows=len(raw), columns=len(raw.columns), raw_duplicates=int(raw.duplicated().sum()),
                 removed_repeated_profiles=len(x)-sum(len(features) for features, _ in splits),
                 missing_by_column={str(k):int(v) for k,v in x.isna().sum().items()},
                 splits=[{"rows":len(ys), "positive":int(ys.sum()), "rate":float(ys.mean())}
                         for _,ys in splits],
                 train_target_by_contact=labels.groupby(training["contact"], dropna=False).mean().to_dict())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    missing = training.isna().mean().sort_values(ascending=False).head(8)
    axes[0].barh(missing.index[::-1], missing.values[::-1], color="#305d91")
    axes[0].set(title="Training missing-value rate", xlabel="Fraction")
    axes[1].bar(["Train","Validation","Test"], [s["rate"] for s in stats["splits"]], color="#158579")
    axes[1].set(title="Outcome prevalence by time", ylabel="Subscription rate", ylim=(0, .7))
    fig.savefig(output / "eda.svg", metadata={"Date": None})
    plt.close(fig)
    numeric = list(training.select_dtypes(include="number").columns)
    stats["train_numeric_summary"] = training[numeric].describe().round(4).to_dict()
    stats["train_categorical_levels"] = {col: training[col].fillna("Unknown").value_counts().to_dict()
                                         for col in training.columns if col not in numeric}
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    for ax, col in zip(axes.flat, ["age", "campaign", "previous", "euribor3m", "emp.var.rate", "cons.conf.idx"]):
        ax.hist(training[col].dropna(), bins=24, color="#305d91")
        ax.set(title=col, ylabel="Training count")
    fig.savefig(output / "distributions.svg", metadata={"Date": None})
    plt.close(fig)
    corr = training[numeric].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    cells = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(numeric)), numeric, rotation=55, ha="right")
    ax.set_yticks(range(len(numeric)), numeric)
    ax.set_title("Spearman correlations — training features")
    fig.colorbar(cells, ax=ax, label="Correlation")
    fig.savefig(output / "correlations.svg", metadata={"Date": None})
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax, col in zip(axes, ["job", "poutcome"]):
        rates = labels.groupby(training[col].fillna("Unknown")).mean().sort_values()
        ax.barh(rates.index, rates, color="#158579")
        ax.set(title=f"Training conversion by {col}", xlabel="Observed subscription rate")
    fig.savefig(output / "category_outcomes.svg", metadata={"Date": None})
    plt.close(fig)
    return stats


def run(raw, output):
    x, y = prepare(raw)
    train, validation, test = ordered_splits(x, y)
    output.mkdir(parents=True, exist_ok=True)
    eda = explore(raw, x, y, [train,validation,test], output)
    results = {}
    fitted = {}
    for name, model in models().items():
        pipeline = make_pipeline(preprocess(train[0]), model)
        start = perf_counter()
        pipeline.fit(*train)
        duration = perf_counter()-start
        validation_scores = pipeline.predict_proba(validation[0])[:,1]
        threshold = cutoff(validation[1], validation_scores)
        results[name] = {"validation":assess(validation[1],validation_scores,threshold),
                         "threshold":threshold,"fit_seconds":round(duration,3)}
        fitted[name] = pipeline
    winner = max(results, key=lambda n: results[n]["validation"]["average_precision"])
    # Lock the selection before looking at any holdout prediction.
    test_probabilities = fitted[winner].predict_proba(test[0])[:,1]
    holdout = assess(test[1], test_probabilities, results[winner]["threshold"])
    fig, ax = plt.subplots(figsize=(8,4), layout="constrained")
    ranking = sorted(results, key=lambda n:results[n]["validation"]["average_precision"])
    ax.barh(ranking, [results[n]["validation"]["average_precision"] for n in ranking], color="#305d91")
    ax.axvline(validation[1].mean(), color="#b24f45", linestyle="--", label="Prevalence")
    ax.set(xlabel="Average precision", title="Validation model comparison", xlim=(0,1))
    ax.legend()
    fig.savefig(output / "leaderboard.svg", metadata={"Date":None})
    plt.close(fig)
    precision, recall, _ = precision_recall_curve(test[1], test_probabilities)
    fig, ax = plt.subplots(figsize=(6.5,4),layout="constrained")
    ax.plot(recall,precision,color="#305d91",label=winner)
    ax.axhline(test[1].mean(),color="#b24f45",linestyle="--",label="Test prevalence")
    ax.set(xlabel="Recall",ylabel="Precision",title="Selected model — held-out precision/recall",
           xlim=(0,1),ylim=(0,1.02))
    ax.legend()
    fig.savefig(output / "holdout_pr.svg",metadata={"Date":None})
    plt.close(fig)
    return {"eda":eda,"validation_models":results,"selected_model":winner,
            "test_prevalence":float(test[1].mean()),"selected_model_test":holdout}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    parser.add_argument("--output",type=Path,default=Path("reports"))
    args = parser.parse_args()
    report = run(read_bank(args.data), args.output)
    (args.output / "results.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))
