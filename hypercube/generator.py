"""
Генератор конфигураций для экспериментов с федеративным обучением.
Использует Latin Hypercube Sampling для равномерного покрытия пространства параметров.

Параметры:
    num_clients:  5, 10, 15, 20, 35, 50
    alpha:        0.01, 0.1, 0.5, 1.0, 10.0, 100.0
    lr:           0.0005, 0.001, 0.003, 0.005, 0.01, 0.05
    local_epochs: 1, 2, 3, 5, 7, 10

Фиксированные параметры:
    num_rounds:        20
    batch_size:        512
    fraction_evaluate: 0.5

Запуск:
    pip install scipy
    python generate_configs.py

Результат:
    configs/configs.json            — индекс всех 150 конфигураций
    configs/run_000/pyproject.toml  — готовый toml для запуска flwr run .
    configs/run_001/pyproject.toml
    ...
"""

import json
import os
import numpy as np
from scipy.stats import qmc

# ─── Сетки значений для каждого параметра ────────────────────────────────────

NUM_CLIENTS_VALUES  = [5, 10, 15, 20, 35, 50]
ALPHA_VALUES        = [0.01, 0.1, 0.3, 0.5, 1.0, 5.0, 10.0, 100.0]
LR_VALUES           = [0.0005, 0.001, 0.003, 0.005, 0.01, 0.05]
LOCAL_EPOCHS_VALUES = [1, 2, 3, 5, 7, 10]

# ─── Фиксированные параметры ──────────────────────────────────────────────────

FIXED = {
    "num-server-rounds": 20,
    "batch-size": 512,
    "fraction-evaluate": 0.5,
}

# ─── Настройки генерации ──────────────────────────────────────────────────────

N_CONFIGS = 150
SEED      = 42


def lhs_to_grid(lhs_sample: np.ndarray, grid: list) -> list:
    """
    Переводит значение Latin Hypercube [0, 1] в индекс сетки.
    lhs_sample — массив значений от 0 до 1
    grid       — список допустимых значений параметра
    """
    indices = np.floor(lhs_sample * len(grid)).astype(int)
    indices = np.clip(indices, 0, len(grid) - 1)
    return [grid[i] for i in indices]


def generate_configs(n: int = N_CONFIGS, seed: int = SEED) -> list[dict]:
    """Генерирует n конфигураций через Latin Hypercube Sampling."""

    # 4 измерения: num_clients, alpha, lr, local_epochs
    sampler = qmc.LatinHypercube(d=4, seed=seed)
    sample  = sampler.random(n=n)  # shape (n, 4), значения в [0, 1)

    num_clients_list  = lhs_to_grid(sample[:, 0], NUM_CLIENTS_VALUES)
    alpha_list        = lhs_to_grid(sample[:, 1], ALPHA_VALUES)
    lr_list           = lhs_to_grid(sample[:, 2], LR_VALUES)
    local_epochs_list = lhs_to_grid(sample[:, 3], LOCAL_EPOCHS_VALUES)

    configs = []
    for i in range(n):
        cfg = {
            "id": i,
            "status": "pending",   # pending | done | error
            "params": {
                "num-clients":    num_clients_list[i],
                "alpha":          alpha_list[i],
                "learning-rate":  lr_list[i],
                "local-epochs":   local_epochs_list[i],
                **FIXED,
            },
            "result": None,        # заполнится после запуска
        }
        configs.append(cfg)

    return configs


def check_coverage(configs: list[dict]) -> None:
    """Печатает сколько раз встречается каждое значение каждого параметра."""
    params = {
        "num-clients":  NUM_CLIENTS_VALUES,
        "alpha":        ALPHA_VALUES,
        "learning-rate": LR_VALUES,
        "local-epochs": LOCAL_EPOCHS_VALUES,
    }

    print("\n=== Покрытие параметров ===")
    for param, grid in params.items():
        values = [c["params"][param] for c in configs]
        print(f"\n{param}:")
        for v in grid:
            count = values.count(v)
            bar   = "█" * count
            print(f"  {str(v):>8} | {bar} ({count})")


TOML_TEMPLATE = """\
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "quickstart-pytorch"
version = "1.0.0"
description = "Federated Learning with PyTorch and Flower (Quickstart Example)"
license = "Apache-2.0"
dependencies = [
    "flwr[simulation]>=1.24.0",
    "flwr-datasets[vision]>=0.5.0",
    "torch==2.8.0",
    "torchvision==0.23.0",
]

[tool.hatch.build.targets.wheel]
packages = ["."]

[tool.flwr.app]
publisher = "flwrlabs"

[tool.flwr.app.components]
serverapp = "pytorchexample.server_app:app"
clientapp = "pytorchexample.client_app:app"

[tool.flwr.app.config]
num-server-rounds = {num_rounds}
fraction-evaluate = {fraction_evaluate}
local-epochs = {local_epochs}
learning-rate = {lr}
batch-size = {batch_size}
alpha = {alpha}

[tool.flwr.federations]
default = "local-simulation-gpu"

[tool.flwr.federations.local-simulation-gpu]
options.num-supernodes = {num_clients}
options.backend.client-resources.num-cpus = 2
options.backend.client-resources.num-gpus = 0.1
"""


def write_toml(cfg: dict, base_dir: str = "configs") -> str:
    """Записывает pyproject.toml для одной конфигурации, возвращает путь."""
    run_dir = os.path.join(base_dir, f"run_{cfg['id']:03d}")
    os.makedirs(run_dir, exist_ok=True)

    p = cfg["params"]
    content = TOML_TEMPLATE.format(
        num_rounds=p["num-server-rounds"],
        fraction_evaluate=p["fraction-evaluate"],
        local_epochs=p["local-epochs"],
        lr=p["learning-rate"],
        batch_size=p["batch-size"],
        alpha=p["alpha"],
        num_clients=p["num-clients"],
    )

    toml_path = os.path.join(run_dir, "pyproject.toml")
    with open(toml_path, "w", encoding="utf-8") as f:
        f.write(content)

    return toml_path


def main():
    os.makedirs("configs", exist_ok=True)
    index_path = "configs/configs.json"

    configs = generate_configs()

    # Проверяем покрытие перед сохранением
    check_coverage(configs)

    # Пишем pyproject.toml для каждой конфигурации
    for cfg in configs:
        toml_path = write_toml(cfg)
        cfg["toml_path"] = toml_path  # сохраняем путь в индекс

    # Сохраняем индекс
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(configs, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Сгенерировано {len(configs)} конфигураций")
    print(f"   Индекс      → {index_path}")
    print(f"   Папки       → configs/run_000/ ... configs/run_{len(configs)-1:03d}/")

    # ── Сводная таблица первых 10 конфигов ───────────────────────────────────
    print("\n" + "─" * 62)
    print(f"  {'ID':>4}  {'clients':>8}  {'alpha':>8}  {'lr':>8}  {'epochs':>7}")
    print("─" * 62)
    for cfg in configs[:10]:
        p = cfg["params"]
        print(
            f"  {cfg['id']:>4}  "
            f"{p['num-clients']:>8}  "
            f"{p['alpha']:>8}  "
            f"{p['learning-rate']:>8}  "
            f"{p['local-epochs']:>7}"
        )
    print(f"  {'...':>4}")
    print("─" * 62)

    # ── Статистика по параметрам ──────────────────────────────────────────────
    all_clients = [c["params"]["num-clients"] for c in configs]
    all_alpha   = [c["params"]["alpha"]       for c in configs]
    all_lr      = [c["params"]["learning-rate"] for c in configs]
    all_epochs  = [c["params"]["local-epochs"] for c in configs]

    print("\n📊 Диапазоны параметров в сгенерированных конфигах:")
    print(f"   num_clients  : {min(all_clients)} – {max(all_clients)}, уникальных значений: {len(set(all_clients))}")
    print(f"   alpha        : {min(all_alpha)} – {max(all_alpha)}, уникальных значений: {len(set(all_alpha))}")
    print(f"   learning_rate: {min(all_lr)} – {max(all_lr)}, уникальных значений: {len(set(all_lr))}")
    print(f"   local_epochs : {min(all_epochs)} – {max(all_epochs)}, уникальных значений: {len(set(all_epochs))}")

    print(f"\n🚀 Запуск экспериментов:")
    print(f"   python run_experiments.py")


if __name__ == "__main__":
    main()