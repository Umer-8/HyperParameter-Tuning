import re
import time
import warnings
import joblib
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score


def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    words = text.split()
    words = [w for w in words if w not in ENGLISH_STOP_WORDS]
    words = [w[:-1] if w.endswith("s") and len(w) > 3 else w for w in words]
    return " ".join(words)


def load_data(path="dataset.csv"):
    df = pd.read_csv(path)
    df["clean_text"] = df["text"].apply(preprocess)
    return df


def split_data(df):
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )
    return X_train, X_test, y_train, y_test


def train_baseline(X_train, y_train, X_test, y_test):
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    start = time.time()
    pipeline.fit(X_train, y_train)
    train_time = time.time() - start
    preds = pipeline.predict(X_test)
    acc = accuracy_score(y_test, preds)
    return pipeline, acc, train_time


def grid_search_tuning(X_train, y_train, X_test, y_test):
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    param_grid = {
        "clf__C": [0.1, 1, 10],
        "clf__solver": ["liblinear", "lbfgs"],
        "clf__penalty": ["l2"],
    }
    grid = GridSearchCV(pipeline, param_grid, cv=5, scoring="accuracy")
    start = time.time()
    grid.fit(X_train, y_train)
    train_time = time.time() - start
    preds = grid.best_estimator_.predict(X_test)
    acc = accuracy_score(y_test, preds)
    return grid.best_estimator_, grid.best_params_, grid.best_score_, acc, train_time


def random_search_tuning(X_train, y_train, X_test, y_test):
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    param_dist = {
        "clf__C": [0.01, 0.1, 1, 10, 100],
        "clf__solver": ["liblinear", "lbfgs"],
        "clf__penalty": ["l1", "l2"],
    }
    valid_dist = []
    for c in param_dist["clf__C"]:
        for s in param_dist["clf__solver"]:
            for p in param_dist["clf__penalty"]:
                if s == "lbfgs" and p == "l1":
                    continue
                valid_dist.append({"clf__C": c, "clf__solver": s, "clf__penalty": p})

    random_search = RandomizedSearchCV(
        pipeline,
        param_distributions={
            "clf__C": param_dist["clf__C"],
            "clf__solver": ["liblinear"],
            "clf__penalty": ["l1", "l2"],
        },
        n_iter=8,
        cv=5,
        scoring="accuracy",
        random_state=42,
    )
    start = time.time()
    random_search.fit(X_train, y_train)
    train_time = time.time() - start
    preds = random_search.best_estimator_.predict(X_test)
    acc = accuracy_score(y_test, preds)
    return random_search.best_estimator_, random_search.best_params_, random_search.best_score_, acc, train_time


def plot_comparison(results, out_path="tuning_comparison.png"):
    names = list(results.keys())
    accs = [results[n]["accuracy"] for n in names]
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(names, accs, color=["gray", "steelblue", "seagreen"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    ax.set_title("Before vs After Hyperparameter Tuning")
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, acc + 0.01, f"{acc:.2f}", ha="center")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    return out_path


def save_best_model(model, path="best_model.pkl"):
    joblib.dump(model, path)
    return path


def predict_text(text, model):
    clean = preprocess(text)
    return model.predict([clean])[0]


def run_cli(model, model_label):
    while True:
        text = input("\nEnter text (or 'quit' to exit): ").strip()
        if text.lower() == "quit":
            break
        if not text:
            continue
        pred = predict_text(text, model)
        print(f"Prediction ({model_label}): {pred}")


def main():
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)

    baseline_model, baseline_acc, baseline_time = train_baseline(X_train, y_train, X_test, y_test)
    print(f"Baseline Accuracy: {baseline_acc:.4f}  (train time: {baseline_time:.3f}s)")

    grid_model, grid_params, grid_cv_score, grid_acc, grid_time = grid_search_tuning(X_train, y_train, X_test, y_test)
    print(f"\nGridSearchCV Best Params: {grid_params}")
    print(f"GridSearchCV Best CV Score: {grid_cv_score:.4f}")
    print(f"GridSearchCV Test Accuracy: {grid_acc:.4f}  (train time: {grid_time:.3f}s)")

    random_model, random_params, random_cv_score, random_acc, random_time = random_search_tuning(X_train, y_train, X_test, y_test)
    print(f"\nRandomizedSearchCV Best Params: {random_params}")
    print(f"RandomizedSearchCV Best CV Score: {random_cv_score:.4f}")
    print(f"RandomizedSearchCV Test Accuracy: {random_acc:.4f}  (train time: {random_time:.3f}s)")

    results = {
        "Before Tuning": {"accuracy": baseline_acc, "time": baseline_time},
        "GridSearchCV": {"accuracy": grid_acc, "time": grid_time},
        "RandomizedSearchCV": {"accuracy": random_acc, "time": random_time},
    }
    print("\nComparison Table")
    print(pd.DataFrame(results).T)

    plot_comparison(results)

    best_label = max(results, key=lambda k: results[k]["accuracy"])
    best_model = {"Before Tuning": baseline_model, "GridSearchCV": grid_model, "RandomizedSearchCV": random_model}[best_label]
    path = save_best_model(best_model)
    print(f"\nBest Model: {best_label} (Accuracy: {results[best_label]['accuracy']:.4f}), saved to {path}")

    run_cli(best_model, best_label)


if __name__ == "__main__":
    main()
