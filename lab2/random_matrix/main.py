"""Лабораторная работа 2. Свойства случайных матриц."""

from pathlib import Path

import numpy as np

from lab2.random_matrix.experiment import Experiment, cdf_distance, sample_spacings
from lab2.random_matrix.plots import save_histograms


SIZES = (2, 4, 16)
SAMPLE_COUNT = 10_000
SEED = 42
BIN_WIDTH = 0.1
ZERO_TOLERANCE = 1e-12
LAB_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = LAB_DIR / "results"


def print_results(experiments: list[Experiment]) -> None:
    """Печатает сводку по ансамблям и сравнение с точным законом для матриц 2×2"""

    print("Ансамбль  n   Средний зазор   Среднее s   P(s < 0.1)   P(s <= 1e-12)    D")
    for result in experiments:
        spacings = result.spacings
        near_zero = np.mean(spacings < BIN_WIDTH)
        zeros = np.mean(spacings <= ZERO_TOLERANCE)
        print(
            f"{result.ensemble:8} {result.size:2} {result.mean_gap:15.6f}"
            f" {spacings.mean():11.6f} {near_zero:11.2%} {zeros:15.2%}"
            f" {cdf_distance(spacings):8.4f}"
        )

    binary_2x2 = next(result for result in experiments if result.binary and result.size == 2)
    gaps = binary_2x2.spacings * binary_2x2.mean_gap
    exact_mean = 2 + np.sqrt(2)
    print(f"\nЗазоры для ±1, n = 2 (точное среднее: {exact_mean:.6f})")
    for gap, probability in ((0.0, 0.25), (4.0, 0.5), (4 * np.sqrt(2), 0.25)):
        observed = np.mean(np.isclose(gaps, gap, rtol=0, atol=ZERO_TOLERANCE))
        print(
            f"Зазор = {gap:.6f}   s = {gap / exact_mean:.6f}"
            f"   P = {probability:.2%}   опыт = {observed:.2%}"
        )


def main() -> None:
    """Проводит эксперименты с заданными параметрами и сохраняет гистограммы"""

    figure_path = RESULTS_DIR / "spacing_histograms.png"
    rng = np.random.default_rng(SEED)
    experiments = [
        sample_spacings(rng, size, SAMPLE_COUNT, binary)
        for binary in (False, True)
        for size in SIZES
    ]
    print_results(experiments)
    save_histograms(experiments, figure_path, BIN_WIDTH)
    print(f"\nГистограммы сохранены в {figure_path}")


if __name__ == "__main__":
    main()
