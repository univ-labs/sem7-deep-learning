"""Лабораторная работа 4: двухслойный перцептрон для данных lipo.csv."""

import csv
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = LAB_DIR.parent / "lab3" / "data" / "lipo.csv"

SIZES = (2, 4, 8, 16, 32)
LEARNING_RATE = 0.03
TOLERANCE = 1e-3
MAX_ITERATIONS = 20_000
SEED = 42


def load_data(path=None):
    """Читает названия признаков, дескрипторы и значения logP."""
    if path is None:
        path = DATA_FILE
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    names = rows[0][2:]
    values = np.array([row[1:] for row in rows[1:] if row], dtype=float)
    return names, values[:, 1:], values[:, 0]


def predict(x, parameters):
    """Вычисляет b₂ + ReLU(XW₁ + b₁)W₂."""
    w1, b1, w2, b2 = parameters
    return np.maximum(x @ w1 + b1, 0) @ w2 + b2


def loss_and_gradients(x, y, parameters):
    """Возвращает MSE и её градиенты по всем параметрам сети."""
    w1, b1, w2, b2 = parameters
    z = x @ w1 + b1
    hidden = np.maximum(z, 0)
    residual = hidden @ w2 + b2 - y
    output_grad = 2 * residual / len(y)
    hidden_grad = (output_grad[:, None] * w2) * (z > 0)
    return float(np.mean(residual**2)), (
        x.T @ hidden_grad,
        hidden_grad.sum(axis=0),
        hidden.T @ output_grad,
        np.sum(output_grad),
    )


def train(x, y, size, decreasing=False):
    """Обучает сеть полным градиентным спуском до заданной нормы градиента."""
    rng = np.random.default_rng(SEED + size)
    parameters = (
        rng.normal(0, np.sqrt(2 / x.shape[1]), (x.shape[1], size)),
        np.zeros(size),
        rng.normal(0, np.sqrt(1 / size), size),
        np.array(0.0),
    )
    for iteration in range(MAX_ITERATIONS + 1):
        loss, gradients = loss_and_gradients(x, y, parameters)
        norm = np.sqrt(sum(float(np.sum(g**2)) for g in gradients))
        if norm < TOLERANCE or iteration == MAX_ITERATIONS:
            return parameters, iteration, norm, loss
        rate = LEARNING_RATE / np.sqrt(1 + iteration / 1000) if decreasing else LEARNING_RATE
        parameters = tuple(p - rate * g for p, g in zip(parameters, gradients))
    raise RuntimeError("Недостижимая ветвь")


def scores(y, prediction):
    """Вычисляет RMSE и R²."""
    mse = np.mean((y - prediction) ** 2)
    return np.sqrt(mse), 1 - np.sum((y - prediction) ** 2) / np.sum((y - y.mean()) ** 2)


def permutation_importance(x, y, parameters, repeats=100):
    """Оценивает увеличение тестовой MSE при перемешивании каждого признака."""
    rng = np.random.default_rng(SEED)
    baseline = np.mean((y - predict(x, parameters)) ** 2)
    values = []
    for feature in range(x.shape[1]):
        losses = []
        for _ in range(repeats):
            shuffled = x.copy()
            shuffled[:, feature] = rng.permutation(shuffled[:, feature])
            losses.append(np.mean((y - predict(shuffled, parameters)) ** 2) - baseline)
        values.append(np.mean(losses))
    return np.array(values)


def main():
    names, x, y = load_data()
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(y))
    n_train = int(len(y) * 0.8)
    train_idx, test_idx = order[:n_train], order[n_train:]
    mean, scale = x[train_idx].mean(axis=0), x[train_idx].std(axis=0)
    scale[scale == 0] = 1
    x_train, x_test = (x[train_idx] - mean) / scale, (x[test_idx] - mean) / scale
    y_train, y_test = y[train_idx], y[test_idx]
    print(f"Объекты: {len(y)}, обучение: {len(y_train)}, тест: {len(y_test)}")
    print(f"ε={LEARNING_RATE}, δ={TOLERANCE}, ограничение={MAX_ITERATIONS}")
    print("режим       нейроны  итераций  сошёлся  норма градиента  RMSE train  RMSE test  R² test")
    results = []
    for decreasing in (False, True):
        for size in SIZES:
            params, iterations, norm, loss = train(x_train, y_train, size, decreasing)
            rmse_train, _ = scores(y_train, predict(x_train, params))
            rmse_test, r2_test = scores(y_test, predict(x_test, params))
            print(f"{'убывающий' if decreasing else 'постоянный':11} {size:7} {iterations:9} {str(norm < TOLERANCE):8} {norm:16.6f} {rmse_train:11.4f} {rmse_test:10.4f} {r2_test:8.4f}")
            results.append((rmse_test, decreasing, size, params))
    design_train = np.column_stack((np.ones(len(y_train)), x_train))
    design_test = np.column_stack((np.ones(len(y_test)), x_test))
    linear = np.linalg.lstsq(design_train, y_train, rcond=None)[0]
    train_rmse, _ = scores(y_train, design_train @ linear)
    test_rmse, test_r2 = scores(y_test, design_test @ linear)
    print(f"Линейная регрессия: RMSE train={train_rmse:.4f}, test={test_rmse:.4f}, R² test={test_r2:.4f}")
    best = min(results, key=lambda row: row[0])
    print(f"Наименьшая тестовая ошибка: режим={'убывающий' if best[1] else 'постоянный'}, нейроны={best[2]}")
    importance = permutation_importance(x_test, y_test, best[3])
    print("Вклад признаков: среднее изменение тестовой MSE при перемешивании")
    for i in np.argsort(importance)[::-1]:
        print(f"{names[i]:10} {importance[i]:+.5f}")


if __name__ == "__main__":
    main()
