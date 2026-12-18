import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .plots import plot_experiments, plot_minimum

X = np.array([0.03, 0.19, 0.34, 0.46, 0.78, 0.81, 1.08, 1.18, 1.39, 1.60, 1.65, 1.90])
Y = np.array([0.67, 0.85, 1.05, 1.00, 1.40, 1.50, 1.30, 1.54, 1.55, 1.68, 1.73, 1.60])
EPOCHS = 600
SEEDS = (42, 43, 44, 45, 46)
L2_STRENGTHS = (0.0, 0.1)
BATCH_SIZES = (1, 3, 6)
LEARNING_RATES = {"GD": 0.015, "SGD": 0.006, "Nesterov": 0.003, "Adam": 0.025}
CASES = [("GD", len(X))] + [
    (method, batch_size)
    for method in ("SGD", "Nesterov", "Adam")
    for batch_size in BATCH_SIZES
]
OUTPUT_DIR = Path(__file__).resolve().parent / "results"


def objective(z):
    return 1 - 0.5 * np.exp(-10 * (z - 0.65) ** 2) - 0.45 * np.exp(-50 * (z - 0.35) ** 2)


def golden_section(function, left, right, tolerance=1e-8):
    ratio = (np.sqrt(5) - 1) / 2
    c = right - ratio * (right - left)
    d = left + ratio * (right - left)
    fc, fd = function(c), function(d)
    while right - left > tolerance:
        if fc <= fd:
            right, d, fd = d, c, fc
            c = right - ratio * (right - left)
            fc = function(c)
        else:
            left, c, fc = c, d, fd
            d = left + ratio * (right - left)
            fd = function(d)
    return (left + right) / 2


def find_minimum():
    # Слева от 0,35 производная строго отрицательна, справа от 0,65 положительна
    grid = np.linspace(0.35, 0.65, 301)
    values = objective(grid)
    candidate_indices = np.flatnonzero(
        (values[1:-1] <= values[:-2]) & (values[1:-1] <= values[2:])
    ) + 1
    candidates = [0.35, 0.65]
    candidates.extend(
        golden_section(objective, grid[i - 1], grid[i + 1]) for i in candidate_indices
    )
    z_min = min(candidates, key=objective)
    return z_min, objective(z_min)


def linear(parameters, x):
    return parameters[..., 0, None] * x + parameters[..., 1, None]


def quadratic(parameters, x):
    w1, w2, b1 = np.moveaxis(parameters, -1, 0)[..., None]
    return w1 * x**2 + w2 * x + b1


def relu_network(parameters, x):
    w11, w12, b11, b12, w21, w22, b21 = np.moveaxis(parameters, -1, 0)[..., None]
    h1 = np.maximum(w11 * x + b11, 0)
    h2 = np.maximum(w12 * x + b12, 0)
    return np.maximum(w21 * h1 + w22 * h2 + b21, 0)


@dataclass(frozen=True)
class Model:
    name: str
    title: str
    predict: Callable
    initial_parameters: tuple[float, ...]
    weight_indices: tuple[int, ...]


MODELS = (
    Model("linear", "Линейная", linear, (0.0, 0.0), (0,)),
    Model("quadratic", "Квадратичная", quadratic, (0.0, 0.0, 0.0), (0, 1)),
    Model(
        "relu",
        "Двухслойная ReLU",
        relu_network,
        (1.0, 1.0, 0.2, -1.0, 0.7, -0.6, 0.5),
        (0, 1, 4, 5),
    ),
)


def weight_norm_squared(model, parameters):
    return np.sum(parameters[..., model.weight_indices] ** 2, axis=-1)


def sse(model, parameters, x, y):
    return np.sum((model.predict(parameters, x) - y) ** 2, axis=-1)


def numerical_gradient(model, parameters, x_batch, y_batch, l2, offsets, step):
    trials = parameters[:, None, :] + offsets
    sse_batch = sse(model, trials, x_batch[:, None, :], y_batch[:, None, :])
    # Масштабирует сумму по батчу до оценки суммы по всей выборке.
    loss = len(X) / x_batch.shape[1] * sse_batch + l2 * weight_norm_squared(model, trials)
    positive, negative = np.split(loss, 2, axis=1)
    return (positive - negative) / (2 * step)


@dataclass
class Experiment:
    model: Model
    method: str
    batch_size: int
    l2: float
    parameters: np.ndarray
    history: np.ndarray


def train(model, method, batch_size, l2):
    generators = [np.random.default_rng(seed) for seed in SEEDS]
    parameter_count = len(model.initial_parameters)
    parameters = np.stack([
        np.array(model.initial_parameters) + rng.normal(0.0, 0.05, parameter_count)
        for rng in generators
    ])
    history = np.empty((EPOCHS + 1, len(SEEDS)))
    history[0] = sse(model, parameters, X, Y)
    difference_step = 1e-5
    identity = np.eye(parameter_count)
    offsets = difference_step * np.concatenate((identity, -identity))

    velocity = np.zeros_like(parameters)
    second_moment = np.zeros_like(parameters)
    step_count = 0
    full_order = np.tile(np.arange(len(X)), (len(SEEDS), 1))
    for epoch in range(EPOCHS):
        learning_rate = LEARNING_RATES[method]
        if method != "GD":
            learning_rate /= np.sqrt(1 + epoch / 30)
        order = full_order if method == "GD" else np.stack([
            rng.permutation(len(X)) for rng in generators
        ])
        for start in range(0, len(X), batch_size):
            batch = order[:, start:start + batch_size]
            gradient_point = parameters + 0.9 * velocity if method == "Nesterov" else parameters
            gradient = numerical_gradient(
                model, gradient_point, X[batch], Y[batch], l2, offsets, difference_step
            )
            if method == "Nesterov":
                velocity = 0.9 * velocity - learning_rate * gradient
                parameters += velocity
            elif method == "Adam":
                step_count += 1
                velocity = 0.9 * velocity + 0.1 * gradient
                second_moment = 0.999 * second_moment + 0.001 * gradient**2
                first_corrected = velocity / (1 - 0.9**step_count)
                second_corrected = second_moment / (1 - 0.999**step_count)
                parameters -= learning_rate * first_corrected / (np.sqrt(second_corrected) + 1e-8)
            else:
                parameters -= learning_rate * gradient
        history[epoch + 1] = sse(model, parameters, X, Y)

    return Experiment(model, method, batch_size, l2, parameters, history)


def write_metrics(experiments, output):
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "model", "optimizer", "batch_size", "l2", "epochs", "repeats", "updates_per_run",
            "sse_mean", "sse_std", "weight_norm_mean", "objective_mean",
        ])
        print("L2    модель     метод       батч  SSE средн.    SSE SD   Норма весов")
        for result in experiments:
            final_sse = result.history[-1]
            norms_squared = weight_norm_squared(result.model, result.parameters)
            sse_mean, sse_std = final_sse.mean(), final_sse.std()
            norm_mean = np.sqrt(norms_squared).mean()
            objective_mean = (final_sse + result.l2 * norms_squared).mean()
            updates = EPOCHS * len(X) // result.batch_size
            writer.writerow([
                result.model.name, result.method, result.batch_size, result.l2, EPOCHS, len(SEEDS),
                updates, f"{sse_mean:.9f}", f"{sse_std:.9f}", f"{norm_mean:.9f}",
                f"{objective_mean:.9f}",
            ])
            print(
                f"{result.l2:<5g} {result.model.name:10} {result.method:10} {result.batch_size:4} "
                f"{sse_mean:10.6f} {sse_std:10.6f} {norm_mean:12.6f}"
            )


def main():
    output = OUTPUT_DIR
    output.mkdir(parents=True, exist_ok=True)

    z_min, f_min = find_minimum()
    print(f"Золотое сечение: z = {z_min:.8f}, f(z) = {f_min:.10f}")
    plot_minimum(objective, z_min, f_min, output)
    experiments = [
        train(model, method, batch_size, l2)
        for l2 in L2_STRENGTHS
        for model in MODELS
        for method, batch_size in CASES
    ]
    plot_experiments(experiments, X, Y, MODELS, L2_STRENGTHS, output)
    write_metrics(experiments, output)
    print(f"Результаты сохранены в {output.resolve()}")


if __name__ == "__main__":
    main()
