import numpy as np
import pytest

from lab2.random_matrix.experiment import cdf_distance, sample_spacings, wigner_density


@pytest.mark.parametrize("binary", [False, True])
def test_sample_spacings_are_normalized(binary):
    result = sample_spacings(np.random.default_rng(42), 4, 100, binary)

    assert result.spacings.shape == (100,)
    assert result.mean_gap > 0
    assert np.all(result.spacings >= 0)
    np.testing.assert_allclose(result.spacings.mean(), 1.0)


def test_wigner_distribution():
    np.testing.assert_allclose(wigner_density(np.array([0.0, 1.0])), [0, np.pi / 2 * np.exp(-np.pi / 4)])
    assert cdf_distance(np.array([0.0, np.sqrt(4 * np.log(2) / np.pi)])) == pytest.approx(0.5)
