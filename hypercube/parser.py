"""
Парсит логи экспериментов и собирает результаты в CSV.

Из каждого log_NNN.txt извлекает:
    - параметры эксперимента (из строки Params)
    - max_accuracy    — максимальная accuracy по всем раундам
    - final_accuracy  — accuracy последнего раунда
    - final_loss      — loss последнего раунда

Результат:
    results.csv

Запуск:
    python parse_logs.py
    python parse_logs.py --logs-dir /path/to/logs
"""

import os
import re
import csv
import json
import argparse

# ─── Пути ────────────────────────────────────────────────────────────────────

HYPERCUBE_DIR = os.path.dirname(os.path.abspath(__file__))
LOGS_DIR      = os.path.join(HYPERCUBE_DIR, "logs")
OUTPUT_CSV    = os.path.join(HYPERCUBE_DIR, "results.csv")

# ─── Regex ───────────────────────────────────────────────────────────────────

RE_ANSI           = re.compile(r'\x1b\[[0-9;]*m')
RE_PARAMS         = re.compile(r'^Params\s*:\s*(\{.+\})', re.MULTILINE)
RE_SERVER_METRIC  = re.compile(r"(\d+):\s*\{'accuracy':\s*'([^']+)',\s*'loss':\s*'([^']+)'\}")
RE_SERVER_SECTION = re.compile(r'ServerApp-side Evaluate Metrics:(.*?)(?=\nINFO\s*:\s*\n\[|\Z)', re.DOTALL)

# ─── Парсинг ─────────────────────────────────────────────────────────────────

def parse_log(log_path: str) -> dict | None:
    """
    Парсит один лог-файл.
    Возвращает словарь с параметрами и метриками или None если лог битый.
    """
    with open(log_path, encoding="utf-8") as f:
        text = RE_ANSI.sub("", f.read())

    # Проверяем что эксперимент завершился успешно
    if "Return code: 0" not in text:
        return None

    # Параметры
    params_match = RE_PARAMS.search(text)
    if not params_match:
        return None
    params = json.loads(params_match.group(1))

    # Секция ServerApp-side Evaluate Metrics
    section_match = RE_SERVER_SECTION.search(text)
    if not section_match:
        return None

    rounds = RE_SERVER_METRIC.findall(section_match.group(1))
    if not rounds:
        return None

    rounds_data     = [(int(r), float(acc), float(loss)) for r, acc, loss in rounds]
    training_rounds = [(r, acc, loss) for r, acc, loss in rounds_data if r > 0]

    if not training_rounds:
        return None

    max_accuracy   = max(acc for _, acc, _ in training_rounds)
    last_round     = max(training_rounds, key=lambda x: x[0])
    final_accuracy = last_round[1]
    final_loss     = last_round[2]

    return {
        "num_clients":    params["num-clients"],
        "alpha":          params["alpha"],
        "learning_rate":  params["learning-rate"],
        "local_epochs":   params["local-epochs"],
        "num_rounds":     params["num-server-rounds"],
        "batch_size":     params["batch-size"],
        "max_accuracy":   round(max_accuracy, 6),
        "final_accuracy": round(final_accuracy, 6),
        "final_loss":     round(final_loss, 6),
    }

# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs-dir", default=LOGS_DIR,
                        help="Папка с логами (по умолчанию: logs/)")
    parser.add_argument("--output", default=OUTPUT_CSV,
                        help="Путь к выходному CSV")
    args = parser.parse_args()

    log_files = sorted(
        f for f in os.listdir(args.logs_dir)
        if f.startswith("log_") and f.endswith(".txt")
    )

    if not log_files:
        print(f"❌ Логов не найдено в {args.logs_dir}")
        return

    results = []
    skipped = []

    for fname in log_files:
        log_path = os.path.join(args.logs_dir, fname)
        row = parse_log(log_path)
        if row:
            results.append(row)
        else:
            skipped.append(fname)

    if not results:
        print("❌ Не удалось распарсить ни одного лога")
        return

    # Пишем CSV
    fieldnames = [
        "num_clients", "alpha", "learning_rate", "local_epochs",
        "num_rounds", "batch_size",
        "max_accuracy", "final_accuracy", "final_loss",
    ]

    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    # Итог
    print(f"\n✅ Распарсено : {len(results)} логов")
    if skipped:
        print(f"⚠️  Пропущено  : {len(skipped)} логов (ошибка или незавершённые)")
        for s in skipped:
            print(f"   - {s}")
    print(f"\n📄 Результаты → {args.output}")

    # Превью
    print(f"\n{'─'*72}")
    print(f"{'clients':>8} {'alpha':>7} {'lr':>8} {'epochs':>7} "
          f"{'max_acc':>9} {'final_acc':>10} {'final_loss':>11}")
    print(f"{'─'*72}")
    for row in results[:10]:
        print(
            f"{row['num_clients']:>8} "
            f"{row['alpha']:>7} "
            f"{row['learning_rate']:>8} "
            f"{row['local_epochs']:>7} "
            f"{row['max_accuracy']:>9.4f} "
            f"{row['final_accuracy']:>10.4f} "
            f"{row['final_loss']:>11.4f}"
        )
    if len(results) > 10:
        print(f"  ... и ещё {len(results) - 10} строк")
    print(f"{'─'*72}")


if __name__ == "__main__":
    main()