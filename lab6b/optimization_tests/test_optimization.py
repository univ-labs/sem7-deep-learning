import numpy as np
import pytest

from lab6b.main import MODELS, X, Y, golden_section, numerical_gradient


def test_golden_section_finds_quadratic_minimum():
    minimum = golden_section(lambda z: (z - 1.25) ** 2, -2.0, 4.0)
    assert minimum == pytest.approx(1.25, abs=1e-7)


@pytest.mark.parametrize("l2", [0.0, 0.1])
def test_numerical_gradient_matches_linear_gradient(l2):
    batch_size = 3
    x, y = X[:batch_size], Y[:batch_size]
    parameters = np.array([[0.7, -0.2]])
    step = 1e-5
    offsets = step * np.concatenate((np.eye(2), -np.eye(2)))
    design = np.column_stack((x, np.ones(batch_size)))

    actual = numerical_gradient(MODELS[0], parameters, x[None, :], y[None, :], l2, offsets, step)
    expected = 2 * len(X) / batch_size * design.T @ (design @ parameters[0] - y)
    expected[0] += 2 * l2 * parameters[0, 0]

    np.testing.assert_allclose(actual[0], expected, atol=1e-8)
