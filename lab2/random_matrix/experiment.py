"""Генерация ансамблей и сравнение зазоров с распределением Вигнера."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass
class Experiment:
    """Хранит параметры ансамбля, средний исходный зазор и нормированные зазоры."""

    size: int
    binary: bool
    mean_gap: float
    spacings: NDArray[np.float64]

    @property
    def ensemble(self) -> str:
        """Возвращает обозначение распределения элементов исходной матрицы."""
        return "±1" if self.binary else "N(0, 1)"


def sample_spacings(
    rng: np.random.Generator, size: int, count: int, binary: bool
) -> Experiment:
    """Генерирует симметричные матрицы и нормирует зазоры между центральными уровнями."""
    shape = (count, size, size)
    entries = (
        rng.choice((-1.0, 1.0), size=shape) if binary else rng.standard_normal(shape)
    )
    matrices = entries + entries.swapaxes(-1, -2)

    # eigvalsh возвращает собственные числа по возрастанию.
    eigenvalues = np.linalg.eigvalsh(matrices)
    middle = size // 2
    gaps = eigenvalues[:, middle] - eigenvalues[:, middle - 1]
    mean_gap = float(np.mean(gaps))
    return Experiment(size, binary, mean_gap, gaps / mean_gap)


def wigner_density(spacings: NDArray[np.float64]) -> NDArray[np.float64]:
    """Вычисляет плотность Вигнера для неотрицательных нормированных зазоров."""
    return (np.pi * spacings / 2) * np.exp(-np.pi * spacings**2 / 4)


def cdf_distance(spacings: NDArray[np.float64]) -> float:
    """Наибольшее расхождение эмпирической и теоретической функций распределения."""
    ordered = np.sort(spacings)
    theoretical = -np.expm1(-np.pi * ordered**2 / 4)
    empirical_right = np.arange(1, ordered.size + 1) / ordered.size
    empirical_left = np.arange(ordered.size) / ordered.size
    return float(
        max(np.max(empirical_right - theoretical), np.max(theoretical - empirical_left))
    )
