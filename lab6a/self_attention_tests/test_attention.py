import numpy as np

from lab6a.self_attention.main import self_attention, softmax, softmax_jacobian


def test_attention_follows_token_permutation():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(2, 4))
    weights = rng.normal(size=(3, 2, 2))
    biases = rng.normal(size=(3, 2))
    order = [2, 0, 3, 1]

    output, attention = self_attention(x, weights, biases)
    changed_output, changed_attention = self_attention(x[:, order], weights, biases)

    np.testing.assert_allclose(attention.sum(axis=0), 1)
    np.testing.assert_allclose(changed_output, output[:, order], atol=1e-12)
    np.testing.assert_allclose(changed_attention, attention[np.ix_(order, order)], atol=1e-12)


def test_softmax_jacobian_matches_finite_differences():
    logits = np.array([1.0, -0.5, 2.0])
    step = 1e-5
    offsets = step * np.eye(logits.size)
    expected = ((softmax(logits + offsets) - softmax(logits - offsets)) / (2 * step)).T

    np.testing.assert_allclose(softmax_jacobian(softmax(logits)), expected, atol=1e-9)


def test_softmax_preserves_small_derivative_after_rounding():
    probabilities = softmax(np.array([1000.0, 900.0]))
    jacobian = softmax_jacobian(probabilities)

    assert np.isfinite(jacobian).all()
    assert jacobian[0, 0] > 0
    np.testing.assert_allclose(jacobian[0, 0], np.exp(-100), atol=0)
