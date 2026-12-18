import csv
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = LAB_DIR / "data" / "lipo.csv"
RESULTS_DIR = LAB_DIR / "results"


def student_critical(df: int, confidence: float = 0.95) -> float:
    log_c = math.lgamma((df + 1) / 2) - math.lgamma(df / 2) - 0.5 * math.log(df * math.pi)

    def area(limit: float) -> float:
        n = 1000
        h = limit / n
        values = [math.exp(log_c - (df + 1) / 2 * math.log1p((i * h) ** 2 / df)) for i in range(n + 1)]
        return h / 3 * (values[0] + values[-1] + 4 * sum(values[1:-1:2]) + 2 * sum(values[2:-1:2]))

    lo, hi = 0.0, 1.0
    while 2 * area(hi) < confidence:
        hi *= 2
    for _ in range(50):
        mid = (lo + hi) / 2
        if 2 * area(mid) < confidence:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def load_data(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.reader(file))
    data = np.array([[float(value) for value in row[1:]] for row in rows[1:]])
    return rows[0][2:], [row[0] for row in rows[1:]], data[:, 0], data[:, 1:]


@dataclass
class Regression:
    coefficients: np.ndarray
    errors: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    standardized: np.ndarray
    predictions: np.ndarray
    residuals: np.ndarray
    n: int
    k: int
    rank: int
    sse: float
    variance: float
    standard_error: float
    r2: float
    tcrit: float
    max_normal_residual: float


def fit_regression(y, features):
    """Считает коэффициенты и статистику модели"""
    x = np.column_stack((np.ones(len(y)), features))
    n, k = x.shape
    b, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank != k or n <= k:
        raise ValueError("Для интервалов необходим полный ранг и число наблюдений больше числа коэффициентов")
    predictions = x @ b
    residuals = y - predictions
    sse = residuals @ residuals
    variance = sse / (n - k)
    standard_error = math.sqrt(variance)
    r2 = 1 - sse / np.sum((y - y.mean()) ** 2)
    _, singular, vt = np.linalg.svd(x, full_matrices=False)
    covariance = variance * ((vt.T / singular**2) @ vt)
    se = np.sqrt(np.diag(covariance))
    tcrit = student_critical(n - k)
    lower, upper = b - tcrit * se, b + tcrit * se
    standardized = b[1:] * features.std(axis=0, ddof=0) / y.std(ddof=0)
    return Regression(
        b, se, lower, upper, standardized, predictions, residuals,
        n, k, rank, sse, variance, standard_error, r2, tcrit,
        float(np.max(np.abs(x.T @ residuals))),
    )


def save_tables(out, names, substances, y, fit):
    with (out / "coefficients.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Признак", "Коэффициент", "Стандартная ошибка", "Нижняя граница 95%", "Верхняя граница 95%", "Стандартизированный коэффициент"])
        for i, name in enumerate(["Константа"] + names):
            writer.writerow([name, fit.coefficients[i], fit.errors[i], fit.lower[i], fit.upper[i], "" if i == 0 else fit.standardized[i - 1]])
    with (out / "residuals.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Вещество", "logP", "Прогноз", "Остаток"])
        writer.writerows(zip(substances, y, fit.predictions, fit.residuals))


def save_diagnostics(out, y, fitted, residuals):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(fitted, residuals, alpha=0.7)
    axes[0].axhline(0, color="black", linewidth=1)
    axes[0].set(xlabel="Прогноз logP", ylabel="Остаток", title="Остатки и прогнозы")
    axes[1].scatter(y, fitted, alpha=0.7)
    low, high = min(y.min(), fitted.min()), max(y.max(), fitted.max())
    axes[1].plot([low, high], [low, high], color="black")
    axes[1].set(xlabel="Измеренный logP", ylabel="Прогноз logP", title="Измерения и прогнозы")
    fig.tight_layout()
    fig.savefig(out / "diagnostics.png", dpi=160)
    plt.close(fig)


def print_summary(out, names, fit):
    print(f"Наблюдений: {fit.n}; коэффициентов: {fit.k}; ранг: {fit.rank}; степени свободы: {fit.n-fit.k}")
    print(f"SSE={fit.sse:.6f}; s²={fit.variance:.6f}; s={fit.standard_error:.6f}; R²={fit.r2:.6f}; t={fit.tcrit:.6f}")
    print(f"Сумма остатков: {sum(fit.residuals):.3e}; максимум |Xᵀe|: {fit.max_normal_residual:.3e}")
    for i in np.argsort(abs(fit.standardized))[::-1]:
        print(f"{names[i]:8} b={fit.coefficients[i+1]: .5f}  95% [{fit.lower[i+1]: .5f}, {fit.upper[i+1]: .5f}]  std={fit.standardized[i]: .5f}")
    print(f"Файлы сохранены в {out}")


def main():
    names, substances, y, features = load_data(DATA_FILE)
    fit = fit_regression(y, features)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_tables(RESULTS_DIR, names, substances, y, fit)
    save_diagnostics(RESULTS_DIR, y, fit.predictions, fit.residuals)
    print_summary(RESULTS_DIR, names, fit)


if __name__ == "__main__":
    main()
