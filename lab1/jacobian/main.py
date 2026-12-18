import numpy as np


def jacobi_eigen(A, epsilon=1e-10, max_iterations=1000):
    A = np.array(A, dtype=float)
    n = A.shape[0]
    V = np.eye(n)
    S = float(np.sum(A[np.triu_indices(n, k=1)] ** 2))

    for _ in range(max_iterations):
        off_diag = np.abs(A - np.diag(np.diag(A)))
        np.fill_diagonal(off_diag, 0)
        p, q = np.unravel_index(np.argmax(off_diag), off_diag.shape)
        apq = A[p, q]

        if p == q or (abs(apq) < epsilon and S < epsilon):
            break

        app = A[p, p]
        aqq = A[q, q]

        C_i = (aqq - app) / (2 * apq)

        if C_i > 0:
            tg_phi = 1 / (C_i + np.sqrt(C_i ** 2 + 1))
        else:
            tg_phi = 1 / (C_i - np.sqrt(C_i ** 2 + 1))

        cos_phi = 1 / np.sqrt(1 + tg_phi ** 2)
        sin_phi = tg_phi * cos_phi

        A_new = A.copy()
        A_new[p, p] = app - apq * tg_phi
        A_new[q, q] = aqq + apq * tg_phi
        A_new[p, q] = 0
        A_new[q, p] = 0

        for r in range(n):
            if r != p and r != q:
                arp = A[r, p]
                arq = A[r, q]
                A_new[r, p] = arp * cos_phi - arq * sin_phi
                A_new[p, r] = A_new[r, p]
                A_new[r, q] = arp * sin_phi + arq * cos_phi
                A_new[q, r] = A_new[r, q]

        V_new = V.copy()
        for r in range(n):
            V_rp = V[r, p]
            V_rq = V[r, q]
            V_new[r, p] = V_rp * cos_phi - V_rq * sin_phi
            V_new[r, q] = V_rp * sin_phi + V_rq * cos_phi

        S = max(S - apq ** 2, 0.0)
        A = A_new
        V = V_new

    eigenvalues = np.diag(A)
    eigenvectors = V
    return eigenvalues, eigenvectors


def main():
    A = np.array([
        [1, 4, 7, 10, 13],
        [4, 7, 10, 13, 16],
        [7, 10, 13, 16, 19],
        [10, 13, 16, 19, 22],
        [13, 16, 19, 22, 25]
    ], dtype=float)

    eigenvalues, eigenvectors = jacobi_eigen(A, epsilon=1e-10)

    print("Собственные числа:")
    print(eigenvalues)
    print("\nСобственные векторы (столбцы):")
    print(eigenvectors)
    print("\nПроверка A @ V = V @ diag(lambda):")
    print(np.allclose(A @ eigenvectors, eigenvectors @ np.diag(eigenvalues)))


if __name__ == '__main__':
    main()
