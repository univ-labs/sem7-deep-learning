"""МНК-анализ липофильности по данным лабораторной работы 3."""

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = LAB_DIR / "data" / "lipo.csv"
RESULTS_DIR = LAB_DIR / "results"


def student_critical(df: int, confidence: float = 0.95) -> float:
    """Двусторонний квантиль Стьюдента: интегрирование плотности и бисекция."""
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
    """Читает названия веществ, целевую переменную и 24 дескриптора."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.reader(file))
    data = np.array([[float(value) for value in row[1:]] for row in rows[1:]])
    return rows[0][2:], [row[0] for row in rows[1:]], data[:, 0], data[:, 1:]


def main():
    names, substances, y, features = load_data(DATA_FILE)
    x = np.column_stack((np.ones(len(y)), features))
    n, k = x.shape
    b, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank != k or n <= k:
        raise ValueError("Для интервалов необходим полный ранг и число наблюдений больше числа коэффициентов")
    fitted = x @ b
    residuals = y - fitted
    sse = residuals @ residuals
    variance = sse / (n - k)
    standard_error = math.sqrt(variance)
    r2 = 1 - sse / np.sum((y - y.mean()) ** 2)
    # SVD обеспечивает устойчивое вычисление (XᵀX)⁻¹ без обращения нормальной матрицы.
    _, singular, vt = np.linalg.svd(x, full_matrices=False)
    covariance = variance * ((vt.T / singular**2) @ vt)
    se = np.sqrt(np.diag(covariance))
    tcrit = student_critical(n - k)
    lower, upper = b - tcrit * se, b + tcrit * se
    standardized = b[1:] * features.std(axis=0, ddof=0) / y.std(ddof=0)
    out = RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    with (out / "coefficients.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Признак", "Коэффициент", "Стандартная ошибка", "Нижняя граница 95%", "Верхняя граница 95%", "Стандартизированный коэффициент"])
        for i, name in enumerate(["Константа"] + names):
            writer.writerow([name, b[i], se[i], lower[i], upper[i], "" if i == 0 else standardized[i - 1]])
    with (out / "residuals.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Вещество", "logP", "Прогноз", "Остаток"])
        writer.writerows(zip(substances, y, fitted, residuals))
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
    print(f"Наблюдений: {n}; коэффициентов: {k}; ранг: {rank}; степени свободы: {n-k}")
    print(f"SSE={sse:.6f}; s²={variance:.6f}; s={standard_error:.6f}; R²={r2:.6f}; t={tcrit:.6f}")
    print(f"Сумма остатков: {sum(residuals):.3e}; максимум |Xᵀe|: {max(abs(x.T @ residuals)):.3e}")
    for i in np.argsort(abs(standardized))[::-1]:
        print(f"{names[i]:8} b={b[i+1]: .5f}  95% [{lower[i+1]: .5f}, {upper[i+1]: .5f}]  std={standardized[i]: .5f}")
    print(f"Файлы сохранены в {out}")


if __name__ == "__main__":
    main()
