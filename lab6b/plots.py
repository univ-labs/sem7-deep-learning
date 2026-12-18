import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_minimum(objective, z_min, f_min, output):
    z = np.linspace(0.0, 1.0, 1000)
    fig, axis = plt.subplots(figsize=(7, 4))
    axis.plot(z, objective(z), label="$f(z)$")
    axis.scatter(z_min, f_min, color="tab:red", zorder=3, label=f"Минимум при z ≈ {z_min:.7f}")
    axis.set(xlabel="$z$", ylabel="$f(z)$")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.savefig(output / "minimum.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_experiments(experiments, x, y, models, l2_strengths, output):
    colors = {"GD": "tab:blue", "SGD": "tab:orange", "Nesterov": "tab:green", "Adam": "tab:red"}
    styles = {1: ":", 3: "-", 6: "--", len(x): "-"}
    x_grid = np.linspace(x.min(), x.max(), 300)
    fits_fig, fits_axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    convergence_fig, convergence_axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")

    for row, l2 in enumerate(l2_strengths):
        for column, model in enumerate(models):
            fit_axis = fits_axes[row, column]
            convergence_axis = convergence_axes[row, column]
            title = f"{model.title}, λ = {l2:g}"
            fit_axis.set(title=title, xlabel="$x$", ylabel="$y$")
            convergence_axis.set(title=title, xlabel="Эпоха", ylabel="Средняя SSE")
            fit_axis.scatter(x, y, s=12, color="black", label="Данные", zorder=3)
            for result in experiments:
                if result.model != model or result.l2 != l2:
                    continue
                label = f"{result.method}, батч {result.batch_size}"
                color = colors[result.method]
                if result.batch_size in (3, len(x)):
                    fit_axis.plot(
                        x_grid, model.predict(result.parameters[0], x_grid), color=color, label=label
                    )
                convergence_axis.semilogy(
                    result.history.mean(axis=1),
                    color=color,
                    linestyle=styles[result.batch_size],
                    label=label,
                )
            fit_axis.grid(alpha=0.22)
            convergence_axis.grid(alpha=0.22)

    for fig, axis, name in (
        (fits_fig, fits_axes[0, 0], "fits.png"),
        (convergence_fig, convergence_axes[0, 0], "convergence.png"),
    ):
        handles, labels = axis.get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=5)
        fig.savefig(output / name, dpi=150)
        plt.close(fig)
