import numpy as np
import pytest

from lab3.linear_regression.main import fit_regression, student_critical


def test_fit_regression_recovers_line():
    features = np.arange(6.0)[:, None]
    y = 2.0 + 3.0 * features[:, 0]

    fit = fit_regression(y, features)

    np.testing.assert_allclose(fit.coefficients, [2.0, 3.0])
    np.testing.assert_allclose(fit.predictions, y)
    np.testing.assert_allclose(fit.residuals, 0, atol=1e-12)
    assert fit.r2 == pytest.approx(1.0)


def test_fit_regression_rejects_duplicate_features():
    feature = np.arange(6.0)
    with pytest.raises(ValueError, match="полный ранг"):
        fit_regression(feature, np.column_stack((feature, feature)))


def test_student_critical_matches_known_quantile():
    assert student_critical(10) == pytest.approx(2.228139, abs=1e-6)
