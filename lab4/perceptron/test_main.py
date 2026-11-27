"""Проверки градиентов и обучения перцептрона."""

import numpy as np

from lab4.perceptron.main import loss_and_gradients, train


def test_gradients_match_finite_differences():
    """Сравнивает все производные с центральными конечными разностями."""
    rng = np.random.default_rng(123)
    x = rng.normal(size=(7, 3))
    y = rng.normal(size=7)
    params = [rng.normal(size=(3, 2)), np.array([1.23, -1.31]), rng.normal(size=2), np.array(0.4)]
    _, gradients = loss_and_gradients(x, y, params)
    step = 1e-6
    for parameter, gradient in zip(params, gradients):
        for index in np.ndindex(parameter.shape):
            original = parameter[index]
            parameter[index] = original + step
            plus, _ = loss_and_gradients(x, y, params)
            parameter[index] = original - step
            minus, _ = loss_and_gradients(x, y, params)
            parameter[index] = original
            np.testing.assert_allclose((plus - minus) / (2 * step), gradient[index], atol=1e-7)


def test_training_reduces_error():
    """Проверяет обучение на простой зависимости."""
    x = np.linspace(-1, 1, 30)[:, None]
    y = 2 * x[:, 0] + 1
    _, _, _, loss = train(x, y, size=4)
    assert loss < 0.01
