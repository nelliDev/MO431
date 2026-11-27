"""Validação numérica da Questão 2: regressão linear, posto e mínimos quadrados."""

import numpy as np

# Dados do dataset D e k-NN reaproveitados da Questão 1, para que a
# comparação do item B.3 use exatamente a mesma previsão de lá.
from questao1 import PRECOS, X_NOVO, distancias, knn_prever
from questao1 import X as ATRIBUTOS

TOL = 1e-12

# Valores obtidos à mão no relatório (frações exatas).
PESOS_EXATOS = np.array([151043 / 233463, 382013 / 778210, -81 / 5276])
PREVISAO_LINEAR_EXATA = 3834907 / 1167315
SOMA_QUADRADOS_RESIDUO = 11166407 / 46692600
PREVISAO_KNN_EXATA = 89 / 30


def matriz_design(atributos: np.ndarray) -> np.ndarray:
    """Acrescenta a coluna de uns (bias, x0 = 1) na primeira posição."""
    return np.column_stack([np.ones(len(atributos)), atributos])


def posto_por_eliminacao(M: np.ndarray, tol: float = 1e-10) -> int:
    """Posto via eliminação gaussiana com pivoteamento parcial.

    Leva M à forma escalonada e conta quantos pivôs têm módulo maior que
    `tol` (relativo à maior entrada de M). Esse número de pivôs é o posto.
    """
    A = M.astype(np.float64).copy()
    n_linhas, n_colunas = A.shape
    limiar = tol * max(1.0, np.max(np.abs(A)))

    linha_pivo = 0
    for coluna in range(n_colunas):
        if linha_pivo == n_linhas:
            break
        i_max = linha_pivo + np.argmax(np.abs(A[linha_pivo:, coluna]))
        if np.abs(A[i_max, coluna]) <= limiar:
            continue  # coluna sem pivô: dependente das anteriores
        A[[linha_pivo, i_max]] = A[[i_max, linha_pivo]]  # troca de linhas
        fatores = A[linha_pivo + 1:, coluna] / A[linha_pivo, coluna]
        A[linha_pivo + 1:] -= np.outer(fatores, A[linha_pivo])
        linha_pivo += 1
    return linha_pivo


def parte_a() -> np.ndarray:
    """A.1: matriz de design; A.2: postos e Rouché-Capelli; A.3: multicolinearidade."""
    X = matriz_design(ATRIBUTOS)
    y = PRECOS
    aumentada = np.column_stack([X, y])

    # A.2 — postos por eliminação, conferidos com np.linalg.matrix_rank.
    posto_X = posto_por_eliminacao(X)
    posto_aumentada = posto_por_eliminacao(aumentada)
    np.testing.assert_equal(X.shape, (6, 3))
    np.testing.assert_equal(posto_X, 3)
    np.testing.assert_equal(posto_aumentada, 4)
    np.testing.assert_equal(np.linalg.matrix_rank(X), posto_X)
    np.testing.assert_equal(np.linalg.matrix_rank(aumentada), posto_aumentada)

    print("Questão 2 — parte A")
    print("A.1 — X =\n", X, "\ny =", y)
    print(f"A.1 — {X.shape[0]} equações e {X.shape[1]} incógnitas (sobredeterminado)")
    print(f"A.2 — rk(X) = {posto_X}; rk([X|y]) = {posto_aumentada}")
    print("A.2 — Valores singulares de [X|y]:",
          np.linalg.svd(aumentada, compute_uv=False))
    print("A.2 — rk(X) < rk([X|y]): sistema Xw = y incompatível")

    # A.3 — coluna redundante x3 = 2,5 x1 e vetor do núcleo n.
    X4 = np.column_stack([X, 2.5 * ATRIBUTOS[:, 0]])
    gram4 = X4.T @ X4
    nucleo = np.array([0.0, 2.5, 0.0, -1.0])
    np.testing.assert_allclose(X4 @ nucleo, 0, atol=TOL, rtol=0)
    np.testing.assert_equal(posto_por_eliminacao(X4), 3)
    np.testing.assert_equal(posto_por_eliminacao(gram4), 3)
    np.testing.assert_equal(np.linalg.matrix_rank(gram4), 3)
    autovalores4 = np.linalg.eigvalsh(gram4)
    assert abs(autovalores4[0]) < 1e-9 * autovalores4[-1], "X4ᵀX4 deveria ser singular."

    # Mínimos quadrados com X4: a solução de norma mínima e a reta w + t n.
    pesos4, *_ = np.linalg.lstsq(X4, y, rcond=None)
    w_hat = np.linalg.solve(X.T @ X, X.T @ y)
    np.testing.assert_allclose(pesos4[1] + 2.5 * pesos4[3], w_hat[1], atol=TOL, rtol=0)
    np.testing.assert_allclose(X4 @ pesos4, X @ w_hat, atol=TOL, rtol=0)

    print("A.3 — rk(X4) = 3; rk(X4ᵀX4) = 3; autovalores de X4ᵀX4:", autovalores4)
    print("A.3 — X4 n =", X4 @ nucleo, "para n = (0, 2.5, 0, -1)")
    print("A.3 — Solução de norma mínima (lstsq):", pesos4)
    print("A.3 — Soluções w4 + t n: pesos diferentes, mesmas previsões")
    for t in (-2.0, 0.0, 1.0, 5.0):
        pesos_t = pesos4 + t * nucleo
        np.testing.assert_allclose(X4 @ pesos_t, X4 @ pesos4, atol=1e-10, rtol=0)
        print(f"  t = {t:4.1f}: w = {pesos_t}, ‖y − X4 w‖₂ = "
              f"{np.linalg.norm(y - X4 @ pesos_t):.10f}")
    return X


def parte_b(X: np.ndarray) -> None:
    """B.1: equações normais; B.2: ortogonalidade do resíduo; B.3: previsão e k-NN."""
    y = PRECOS
    gram = X.T @ X
    lado_direito = X.T @ y

    # B.1 — matriz de Gram e lado direito calculados à mão no relatório.
    np.testing.assert_allclose(
        gram, [[6, 34.5, 177], [34.5, 235.25, 1032.5], [177, 1032.5, 5755]],
        atol=TOL, rtol=0)
    np.testing.assert_allclose(lado_direito, [18.1, 121.95, 533], atol=TOL, rtol=0)
    np.testing.assert_allclose(np.linalg.det(gram), 116731.5, rtol=1e-12)

    pesos = np.linalg.solve(gram, lado_direito)
    pesos_lstsq, *_ = np.linalg.lstsq(X, y, rcond=None)
    np.testing.assert_allclose(pesos, PESOS_EXATOS, atol=TOL, rtol=0)
    np.testing.assert_allclose(pesos, pesos_lstsq, atol=TOL, rtol=0)

    print("\nQuestão 2 — parte B")
    print("B.1 — XᵀX =\n", gram, "\nXᵀy =", lado_direito)
    print("B.1 — ŵ (solve) =", pesos)
    print("B.1 — Diferença máxima solve/lstsq:", np.max(np.abs(pesos - pesos_lstsq)))

    # B.2 — ortogonalidade do resíduo e decomposição de Pitágoras.
    previsto = X @ pesos
    residuo = y - previsto
    erro_ortogonalidade = np.linalg.norm(X.T @ residuo, ord=np.inf)
    assert erro_ortogonalidade < 1e-10, "O resíduo não é ortogonal às colunas de X."
    np.testing.assert_allclose(residuo @ residuo, SOMA_QUADRADOS_RESIDUO, atol=TOL, rtol=0)
    np.testing.assert_allclose(y @ y, previsto @ previsto + residuo @ residuo,
                               atol=1e-10, rtol=0)

    print("B.2 — ê =", residuo)
    print(f"B.2 — ‖Xᵀê‖∞ = {erro_ortogonalidade:.3e}; ‖ê‖₂ = {np.linalg.norm(residuo):.6f}")
    print(f"B.2 — ‖y‖² = {y @ y:.10f}; ‖ŷ‖² + ‖ê‖² = "
          f"{previsto @ previsto + residuo @ residuo:.10f}; ⟨ŷ, ê⟩ = {previsto @ residuo:.3e}")

    # B.3 — previsão linear e comparação com o k-NN da Questão 1 (L2, k = 3).
    previsao_linear = float(np.concatenate([[1.0], X_NOVO]) @ pesos)
    _, previsao_knn, vizinhos = knn_prever(distancias(ATRIBUTOS, X_NOVO)["L2"], k=3)
    np.testing.assert_allclose(previsao_linear, PREVISAO_LINEAR_EXATA, atol=TOL, rtol=0)
    np.testing.assert_allclose(previsao_knn, PREVISAO_KNN_EXATA, atol=TOL, rtol=0)
    np.testing.assert_array_equal(vizinhos, [4, 5, 1])

    print(f"B.3 — ŷ_lin = {previsao_linear:.6f}")
    print(f"B.3 — ŷ_kNN (Questão 1, L2, k = 3, vizinhos {vizinhos}) = {previsao_knn:.6f}")
    print(f"B.3 — Diferença ŷ_lin − ŷ_kNN = {previsao_linear - previsao_knn:.6f}")


def main() -> None:
    """Executa as duas partes da questão."""
    X = parte_a()
    parte_b(X)


if __name__ == "__main__":
    main()
