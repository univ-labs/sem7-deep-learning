import numpy as np
import pytest

from lab1.jacobian.main import jacobi_eigen


@pytest.mark.parametrize(
    "matrix",
    [
        [[5.0]],
        [[3.0, 0.0], [0.0, -2.0]],
        [[2.0, 1.0], [1.0, 2.0]],
        [[4.0, -2.0, 1.0], [-2.0, 3.0, 0.5], [1.0, 0.5, -1.0]],
        [[1.0, 4.0, 7.0, 10.0, 13.0],
         [4.0, 7.0, 10.0, 13.0, 16.0],
         [7.0, 10.0, 13.0, 16.0, 19.0],
         [10.0, 13.0, 16.0, 19.0, 22.0],
         [13.0, 16.0, 19.0, 22.0, 25.0]],
    ],
    ids=["scalar", "diagonal", "equal-diagonal", "symmetric", "lab-example"],
)
def test_eigendecomposition(matrix):
    """Проверяет собственные значения и ортонормированные векторы"""

    matrix = np.asarray(matrix)
    eigenvalues, eigenvectors = jacobi_eigen(matrix)

    assert eigenvalues.shape == (len(matrix),)
    assert eigenvectors.shape == matrix.shape
    np.testing.assert_allclose(
        np.sort(eigenvalues), np.linalg.eigvalsh(matrix), atol=1e-8, rtol=1e-8
    )
    np.testing.assert_allclose(
        matrix @ eigenvectors, eigenvectors * eigenvalues, atol=1e-8, rtol=1e-8
    )
    np.testing.assert_allclose(
        eigenvectors.T @ eigenvectors, np.eye(len(matrix)), atol=1e-8
    )


def test_does_not_modify_input():
    """Проверяет, что входная матрица не изменяется"""

    matrix = np.array([[2, 1], [1, 3]])
    original = matrix.copy()

    jacobi_eigen(matrix)

    np.testing.assert_array_equal(matrix, original)


def test_zero_iterations_returns_initial_diagonal_and_identity():
    """Проверяет результат без выполнения итераций"""

    matrix = [[2, 1], [1, 3]]

    eigenvalues, eigenvectors = jacobi_eigen(matrix, max_iterations=0)

    np.testing.assert_array_equal(eigenvalues, [2, 3])
    np.testing.assert_array_equal(eigenvectors, np.eye(2))
