"""
Строит тепловые карты по результатам экспериментов из results.csv.

Карты:
    1. num_clients × alpha      (усреднение по lr и epochs)
    2. lr × local_epochs        (усреднение по num_clients и alpha)
    3. num_clients × lr         (усреднение по alpha и epochs)
    4. alpha × local_epochs     (усреднение по num_clients и lr)

Запуск:
    pip install pandas matplotlib seaborn
    python heatmaps.py
    python heatmaps.py --csv results.csv --out heatmaps/
"""

import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns

# ─── Настройки ────────────────────────────────────────────────────────────────

HYPERCUBE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV   = os.path.join(HYPERCUBE_DIR, "results.csv")
DEFAULT_OUT   = os.path.join(HYPERCUBE_DIR, "heatmaps")

METRIC = "max_accuracy"   # max_accuracy | final_accuracy | final_loss

# Пары осей для тепловых карт
HEATMAP_PAIRS = [
    ("num_clients",   "alpha",        "Клиенты × Alpha (Дирихле)"),
    ("learning_rate", "local_epochs", "LR × Локальные эпохи"),
    ("num_clients",   "learning_rate","Клиенты × LR"),
    ("alpha",         "local_epochs", "Alpha × Локальные эпохи"),
    ("num_clients",   "local_epochs", "Клиенты × Локальные эпохи"),
    ("alpha",         "learning_rate","Alpha × LR"),
]

# ─── Построение ───────────────────────────────────────────────────────────────

def build_heatmap(df: pd.DataFrame, x_col: str, y_col: str,
                  title: str, metric: str, ax: plt.Axes) -> None:
    """Строит одну тепловую карту на переданных осях."""

    pivot = (
        df.groupby([y_col, x_col])[metric]
        .mean()
        .reset_index()
        .pivot(index=y_col, columns=x_col, values=metric)
    )

    # Сортируем оси по возрастанию
    pivot = pivot.sort_index(ascending=False)   # y сверху вниз по убыванию
    pivot = pivot[sorted(pivot.columns)]

    sns.heatmap(
        pivot,
        ax=ax,
        annot=True,
        fmt=".3f",
        cmap="RdYlGn",
        vmin=0.0,
        vmax=1.0,
        linewidths=0.5,
        linecolor="#e0e0e0",
        cbar_kws={"shrink": 0.8, "label": metric},
        annot_kws={"size": 8},
    )

    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel(x_col.replace("_", " "), fontsize=10)
    ax.set_ylabel(y_col.replace("_", " "), fontsize=10)
    ax.tick_params(axis="both", labelsize=8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",    default=DEFAULT_CSV, help="Путь к results.csv")
    parser.add_argument("--out",    default=DEFAULT_OUT, help="Папка для сохранения")
    parser.add_argument("--metric", default=METRIC,
                        choices=["max_accuracy", "final_accuracy", "final_loss"],
                        help="Метрика для визуализации")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    df = pd.read_csv(args.csv)
    print(f"✅ Загружено {len(df)} строк из {args.csv}")
    print(f"   Метрика: {args.metric}\n")

    # ── Общая фигура 2×2 ─────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(
        f"Тепловые карты: {args.metric}\n"
        f"(значения усреднены по остальным параметрам)",
        fontsize=14, fontweight="bold", y=1.01
    )

    for ax, (x_col, y_col, title) in zip(axes.flat, HEATMAP_PAIRS):
        build_heatmap(df, x_col, y_col, title, args.metric, ax)

    plt.tight_layout()

    combined_path = os.path.join(args.out, f"heatmaps_{args.metric}.png")
    fig.savefig(combined_path, dpi=150, bbox_inches="tight")
    print(f"📊 Общая карта (2×2) → {combined_path}")
    plt.close(fig)

    # ── Отдельные файлы для каждой пары ──────────────────────────────────────
    for x_col, y_col, title in HEATMAP_PAIRS:
        fig, ax = plt.subplots(figsize=(8, 6))
        build_heatmap(df, x_col, y_col, title, args.metric, ax)
        plt.tight_layout()

        fname = f"heatmap_{y_col}_vs_{x_col}.png"
        fpath = os.path.join(args.out, fname)
        fig.savefig(fpath, dpi=150, bbox_inches="tight")
        print(f"   → {fpath}")
        plt.close(fig)

    print(f"\n✅ Готово. Все карты в папке: {args.out}")


if __name__ == "__main__":
    main()