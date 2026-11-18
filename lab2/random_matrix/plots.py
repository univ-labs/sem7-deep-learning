"""Гистограммы нормированных зазоров и плотность Вигнера."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiment import Experiment, wigner_density


def save_histograms(
    experiments: list[Experiment], destination: Path, bin_width: float
) -> None:
    """Сохраняет в PNG гистограммы всех ансамблей с кривой Вигнера."""
    sizes = sorted({result.size for result in experiments})
    x_max = max(4, int(np.ceil(max(result.spacings.max() for result in experiments))))
    edges = np.linspace(0, x_max, round(x_max / bin_width) + 1)
    x = np.linspace(0, x_max, 400)
    density = wigner_density(x)
    figure, axes = plt.subplots(
        len(sizes), 2, figsize=(10, 8.4), sharex=True, squeeze=False, layout="constrained"
    )
    figure.get_layout_engine().set(rect=(0, 0, 1, 0.91))
    figure.suptitle("Зазоры между центральными собственными числами", fontsize=16, y=0.98)
    figure.supxlabel("Нормированный зазор $s$")
    figure.supylabel("Плотность вероятности")

    for result in experiments:
        axis = axes[sizes.index(result.size), int(result.binary)]
        _, _, bars = axis.hist(
            result.spacings, bins=edges, density=True,
            color="#a9c9e9", edgecolor="#537da7", linewidth=0.65,
        )
        curve, = axis.plot(x, density, color="#a12e20", linewidth=2)
        axis.set_title(f"{result.ensemble} · {result.size} × {result.size}", loc="left")
        axis.set(xlim=(0, x_max), ylim=(0, None))
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#dee6ee")

    figure.legend(
        handles=[bars, curve], labels=["Гистограмма", "Плотность Вигнера"],
        loc="upper center", bbox_to_anchor=(0.5, 0.945),
        ncols=2, frameon=False, borderaxespad=0,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        figure.savefig(destination, dpi=160)
    finally:
        plt.close(figure)
