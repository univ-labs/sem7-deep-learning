import numpy as np


def softmax(values, axis=-1):
    exps = np.exp(values - np.max(values, axis=axis, keepdims=True))
    return exps / exps.sum(axis=axis, keepdims=True)


def self_attention(x, weights, biases):
    queries, keys, values = weights @ x + biases[:, :, None]
    scores = keys.T @ queries / np.sqrt(x.shape[0])
    attention = softmax(scores, axis=0)
    return values @ attention, attention


def softmax_jacobian(probabilities):
    jacobian = -np.outer(probabilities, probabilities)
    np.fill_diagonal(jacobian, 0)
    # p_i * (1 - p_i) = sum_{j != i} p_i * p_j, даже если p_i округлилось до 1.
    np.fill_diagonal(jacobian, -jacobian.sum(axis=1))
    return jacobian


def main():
    dimension = 3
    tokens = 4
    flat_size = dimension * tokens
    hidden = flat_size
    attention_parameters = 3 * dimension * (dimension + 1)
    perceptron_parameters = (2 * flat_size + 1) * hidden + flat_size
    print(f"Задача 1. Число параметров при D={dimension}, N={tokens}, H={hidden}")
    print(f"Q, K и V вместе - {attention_parameters} обучаемых параметров")
    print(f"Матрица внимания - {tokens**2} элементов, 0 обучаемых параметров")
    print(f"Двухслойный перцептрон - {perceptron_parameters} обучаемых параметров")

    rng = np.random.default_rng(42)
    x = rng.normal(size=(dimension, tokens))
    weights = rng.normal(size=(3, dimension, dimension))
    biases = rng.normal(size=(3, dimension))
    permutation = np.array([
        [0, 0, 1, 0],
        [1, 0, 0, 0],
        [0, 0, 0, 1],
        [0, 1, 0, 0],
    ])
    output, attention = self_attention(x, weights, biases)
    permuted_output, permuted_attention = self_attention(x @ permutation, weights, biases)
    expected_output = output @ permutation
    expected_attention = permutation.T @ attention @ permutation
    np.testing.assert_allclose(permuted_output, expected_output, rtol=0, atol=1e-12)
    np.testing.assert_allclose(permuted_attention, expected_attention, rtol=0, atol=1e-12)
    output_error = np.max(np.abs(permuted_output - expected_output))
    attention_error = np.max(np.abs(permuted_attention - expected_attention))
    print("\nЗадача 2. Проверка эквивариантности при перестановке столбцов")
    print(f"Максимум |Sa(XP) - Sa(X)P| = {output_error:.3e}")
    print(f"Максимум |A(XP) - P.T @ A(X) @ P| = {attention_error:.3e}")

    logits = np.array([-3.0, 1.0, 100.0, 5.0, -1.0])
    probabilities = softmax(logits)
    jacobian = softmax_jacobian(probabilities)
    print("\nЗадача 3. Производные softmax")
    with np.printoptions(precision=6, suppress=False, linewidth=100):
        print("softmax(z) =", probabilities)
        print(f"1 - y[3] ~ {probabilities[[0, 1, 3, 4]].sum():.6e}")
        print("Якобиан dy[i]/dz[j]")
        print(jacobian)
    print(f"Максимум |dy[i]/dz[j]| = {np.max(np.abs(jacobian)):.6e}")


if __name__ == "__main__":
    main()
