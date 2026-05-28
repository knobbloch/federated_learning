"""
Обучает RandomForest на результатах экспериментов.
Предсказывает max_accuracy по гиперпараметрам.

Выводит:
    - метрики качества (R², MAE) на кросс-валидации
    - важность параметров (feature importance)
    - пример предсказания для новой конфигурации
    - график feature importance → model_feature_importance.png

Запуск:
    pip install pandas scikit-learn matplotlib
    python model.py
    python model.py --csv results.csv
"""

import os
import argparse
import matplotlib
matplotlib.use('Agg')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_validate, KFold
from sklearn.metrics import r2_score, mean_absolute_error


HYPERCUBE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV   = os.path.join(HYPERCUBE_DIR, "results.csv")
DEFAULT_OUT   = os.path.join(HYPERCUBE_DIR, "model_feature_importance.png")

FEATURES = ["num_clients", "alpha", "learning_rate", "local_epochs"]
TARGET   = "max_accuracy"

FEATURE_NAMES_RU = {
    "num_clients":   "Число клиентов",
    "alpha":         "Alpha (Дирихле)",
    "learning_rate": "Скорость обучения",
    "local_epochs":  "Локальные эпохи",
}

def train_and_evaluate(df: pd.DataFrame):
    X = df[FEATURES].values
    y = df[TARGET].values

    model = RandomForestRegressor(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )

    # Кросс-валидация 5-fold
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = cross_validate(
        model, X, y, cv=cv,
        scoring=["r2", "neg_mean_absolute_error"],
        return_train_score=False,
    )

    r2_scores  = cv_results["test_r2"]
    mae_scores = -cv_results["test_neg_mean_absolute_error"]

    print("\n=== Качество модели (5-fold кросс-валидация) ===")
    print(f"  R²  : {r2_scores.mean():.4f} ± {r2_scores.std():.4f}")
    print(f"  MAE : {mae_scores.mean():.4f} ± {mae_scores.std():.4f}")

    model.fit(X, y)

    return model, r2_scores, mae_scores


def print_feature_importance(model, feature_names):
    importances = model.feature_importances_
    indices     = np.argsort(importances)[::-1]

    print("\n=== Важность параметров ===")
    for i, idx in enumerate(indices):
        name = FEATURE_NAMES_RU[feature_names[idx]]
        print(f"  {i+1}. {name:<25} {importances[idx]:.4f} ({importances[idx]*100:.1f}%)")

    return importances, indices


def plot_feature_importance(importances, feature_names, out_path):
    indices = np.argsort(importances)

    fig, ax = plt.subplots(figsize=(8, 5))

    colors = ["#d73027" if importances[i] == max(importances) else "#4575b4"
              for i in indices]

    bars = ax.barh(
        [FEATURE_NAMES_RU[feature_names[i]] for i in indices],
        importances[indices],
        color=colors,
        edgecolor="white",
        height=0.6,
    )

    for bar, idx in zip(bars, indices):
        ax.text(
            bar.get_width() + 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"{importances[idx]*100:.1f}%",
            va="center", ha="left", fontsize=10
        )

    ax.set_xlabel("Важность признака", fontsize=11)
    ax.set_title("Важность гиперпараметров\n(RandomForest, 500 деревьев)", fontsize=12, fontweight="bold")
    ax.set_xlim(0, max(importances) * 1.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", labelsize=10)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\n📊 График важности → {out_path}")
    plt.close(fig)


def predict_examples(model):
    """Предсказывает accuracy для нескольких примеров конфигураций."""

    examples = [
        {"num_clients": 10, "alpha": 1.0,   "learning_rate": 0.005, "local_epochs": 5},
        {"num_clients": 50, "alpha": 0.01,  "learning_rate": 0.001, "local_epochs": 1},
        {"num_clients": 5,  "alpha": 100.0, "learning_rate": 0.05,  "local_epochs": 10},
        {"num_clients": 20, "alpha": 0.5,   "learning_rate": 0.01,  "local_epochs": 3},
        {"num_clients": 35, "alpha": 10.0,  "learning_rate": 0.003, "local_epochs": 7},
    ]

    print("\n=== Примеры предсказаний ===")
    print(f"  {'clients':>8} {'alpha':>7} {'lr':>8} {'epochs':>7} │ {'предсказание':>14}")
    print("  " + "─" * 55)

    for ex in examples:
        X = [[ex["num_clients"], ex["alpha"], ex["learning_rate"], ex["local_epochs"]]]
        pred = model.predict(X)[0]
        print(
            f"  {ex['num_clients']:>8} "
            f"{ex['alpha']:>7} "
            f"{ex['learning_rate']:>8} "
            f"{ex['local_epochs']:>7} │ "
            f"{pred:>14.4f}"
        )


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=DEFAULT_CSV, help="Путь к results.csv")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Путь к графику")
    args = parser.parse_args()

    df = pd.read_csv(args.csv).dropna(subset=[TARGET])
    print(f"✅ Загружено {len(df)} строк (после удаления NaN)")

    model, r2_scores, mae_scores = train_and_evaluate(df)
    importances, indices         = print_feature_importance(model, FEATURES)
    plot_feature_importance(importances, FEATURES, args.out)
    predict_examples(model)

    print(f"\n{'─'*55}")
    print(f"R² = {r2_scores.mean():.4f} означает что модель объясняет")
    print(f"{r2_scores.mean()*100:.1f}% дисперсии точности по параметрам.")
    print(f"MAE = {mae_scores.mean():.4f} — средняя ошибка предсказания в единицах accuracy.")


if __name__ == "__main__":
    main()