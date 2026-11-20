"""Validação numérica da Questão 3."""

import numpy as np

TOL = 1e-12


def parte_a() -> tuple[np.ndarray, np.ndarray]:
    """Valida a projeção ortogonal e o resíduo."""
    matriz = np.array([[1, 1], [0, 1], [1, 0]], dtype=np.float64)
    alvo = np.array([4, 1, 1], dtype=np.float64)
    normal = np.array([1, -1, -1], dtype=np.float64)
    gram = matriz.T @ matriz
    lado_direito = matriz.T @ alvo
    pesos = np.linalg.solve(gram, lado_direito)
    pesos_lstsq, _, posto, _ = np.linalg.lstsq(matriz, alvo, rcond=None)
    projecao = matriz @ pesos
    residuo = alvo - projecao

    np.testing.assert_allclose(normal @ matriz, 0, atol=TOL, rtol=0)
    np.testing.assert_allclose(normal @ alvo, 2, atol=TOL, rtol=0)
    np.testing.assert_equal(posto, 2)
    np.testing.assert_allclose(gram @ pesos, lado_direito, atol=TOL, rtol=0)
    np.testing.assert_allclose(pesos, pesos_lstsq, atol=TOL, rtol=0)
    np.testing.assert_allclose(pesos, [5/3, 5/3], atol=TOL, rtol=0)
    np.testing.assert_allclose(projecao, [10/3, 5/3, 5/3], atol=TOL, rtol=0)
    np.testing.assert_allclose(residuo, [2/3, -2/3, -2/3], atol=TOL, rtol=0)
    np.testing.assert_allclose(projecao + residuo, alvo, atol=TOL, rtol=0)
    erro = np.linalg.norm(matriz.T @ residuo, ord=np.inf)
    assert erro < 1e-14, "O resíduo não é ortogonal às colunas de A."

    print("Questão 3 — parte A")
    print("A.1 — Condição v₁ − v₂ − v₃ = 0; valor para y:", normal @ alvo)
    print("Equações normais: AᵀA =\n", gram, "\nAᵀy =", lado_direito)
    print("A.2 — Pesos =", pesos, "; projeção =", projecao)
    print("A.3 — Resíduo =", residuo, "; ‖Aᵀe‖∞ =", erro)
    print("Decomposição: y =", projecao, "+", residuo)
    diferenca = np.max(np.abs(pesos - pesos_lstsq))
    print("A.2 — Diferença máxima solve/lstsq:", diferenca)
    print("A.2 — Diferença solve/lstsq abaixo de 1e-15:", diferenca < 1e-15)
    return matriz, gram


def parte_b(matriz: np.ndarray, gram: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Valida a decomposição espectral e o condicionamento."""
    autovalores = np.array([3.0, 1.0])
    q = np.array([[1, 1], [1, -1]], dtype=np.float64) / np.sqrt(2)
    autovalores_np, q_np = np.linalg.eigh(gram)
    autovalores_np, q_np = autovalores_np[::-1], q_np[:, ::-1]
    sinais = np.sign(np.sum(q * q_np, axis=0))
    cond_gram = np.linalg.cond(gram)
    cond_matriz = np.linalg.cond(matriz)

    np.testing.assert_allclose(gram, [[2, 1], [1, 2]], atol=TOL, rtol=0)
    np.testing.assert_allclose(autovalores_np, autovalores, atol=TOL, rtol=0)
    np.testing.assert_allclose(q_np * sinais, q, atol=TOL, rtol=0)
    np.testing.assert_allclose(q.T @ q, np.eye(2), atol=TOL, rtol=0)
    np.testing.assert_allclose(q @ np.diag(autovalores) @ q.T, gram, atol=TOL, rtol=0)
    assert np.all(autovalores_np > TOL), "A matriz de Gram não é definida positiva."
    np.testing.assert_allclose(cond_gram, 3, atol=TOL, rtol=0)
    np.testing.assert_allclose(cond_matriz, np.sqrt(3), atol=TOL, rtol=0)
    np.testing.assert_allclose(cond_gram, cond_matriz**2, atol=TOL, rtol=0)

    print("\nQuestão 3 — parte B")
    print("B.1 — S =\n", gram, "\nAutovalores analíticos =", autovalores, "\nQ analítica =\n", q)
    print("Autovalores calculados =", autovalores_np, "\nAutovetores calculados =\n", q_np)
    print("Polinômio característico: λ² − 4λ + 3; QΛQᵀ =\n", q @ np.diag(autovalores) @ q.T)
    print("B.2 — Autovalores positivos de S:", autovalores_np)
    print("B.3 — κ(S) =", cond_gram, "; κ(A) =", cond_matriz)
    verdadeiro = np.ones(2)
    for epsilon in (1e-4, 1e-6, 1e-8):
        teste = np.array([[1, 1], [epsilon, 0], [0, epsilon]])
        alvo = teste @ verdadeiro
        erro = lambda solucao: np.linalg.norm(solucao - verdadeiro) / np.linalg.norm(verdadeiro)
        try:
            erro_normal = erro(np.linalg.solve(teste.T @ teste, teste.T @ alvo))
        except np.linalg.LinAlgError:
            erro_normal = None
        erro_svd = erro(np.linalg.lstsq(teste, alvo, rcond=None)[0])
        q_teste, r_teste = np.linalg.qr(teste, mode="reduced")
        erro_qr = erro(np.linalg.solve(r_teste, q_teste.T @ alvo))
        print(f"B.3 — ε={epsilon:g}, κ={np.linalg.cond(teste):.12g}, "
              f"erro normal={'singular' if erro_normal is None else f'{erro_normal:.12g}'}, "
              f"erro lstsq={erro_svd:.12g}, erro QR={erro_qr:.12g}")
        if epsilon == 1e-8:
            assert erro_svd < 1e-10 and erro_qr < 1e-10
            assert erro_normal is None or erro_normal > 1e-3
    return autovalores, q


def parte_c(matriz: np.ndarray, autovalores: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Constrói e valida a SVD reduzida."""
    sigma = np.sqrt(autovalores)
    u = (matriz @ v) / sigma
    u_np, sigma_np, vt_np = np.linalg.svd(matriz, full_matrices=False)
    v_np = vt_np.T
    sinais = np.sign(np.sum(v * v_np, axis=0))
    termos = np.array([sigma[i] * np.outer(u[:, i], v[:, i]) for i in range(2)])
    u_analitico = np.array([[2/np.sqrt(6), 0], [1/np.sqrt(6), -1/np.sqrt(2)],
                            [1/np.sqrt(6), 1/np.sqrt(2)]])
    termo_1 = np.array([[1, 1], [0.5, 0.5], [0.5, 0.5]])
    termo_2 = np.array([[0, 0], [-0.5, 0.5], [0.5, -0.5]])

    np.testing.assert_allclose(sigma, [np.sqrt(3), 1], atol=TOL, rtol=0)
    np.testing.assert_allclose(sigma_np, sigma, atol=TOL, rtol=0)
    np.testing.assert_allclose(v_np * sinais, v, atol=TOL, rtol=0)
    np.testing.assert_allclose(u_np * sinais, u, atol=TOL, rtol=0)
    np.testing.assert_allclose(u, u_analitico, atol=TOL, rtol=0)
    np.testing.assert_allclose(u.T @ u, np.eye(2), atol=TOL, rtol=0)
    np.testing.assert_allclose(termos[0], termo_1, atol=TOL, rtol=0)
    np.testing.assert_allclose(termos[1], termo_2, atol=TOL, rtol=0)
    np.testing.assert_allclose(termos.sum(axis=0), matriz, atol=TOL, rtol=0)

    print("\nQuestão 3 — parte C")
    print("C.1 — σ =", sigma, "\nV =\n", v, "\nU =\n", u)
    print("C.2 — Termos de posto 1:\n", termos[0], "\n", termos[1])
    return u, sigma, v


def parte_d(matriz: np.ndarray, u: np.ndarray, sigma: np.ndarray, v: np.ndarray) -> None:
    """Valida a aproximação de posto 1 e a decomposição polar."""
    aproximacao = sigma[0] * np.outer(u[:, 0], v[:, 0])
    erro = np.linalg.norm(matriz - aproximacao, ord=2)
    ortogonal = u @ v.T
    positiva = (v * sigma) @ v.T
    raiz3 = np.sqrt(3)
    ortogonal_analitica = np.array([
        [1/raiz3, 1/raiz3],
        [(1/raiz3 - 1)/2, (1/raiz3 + 1)/2],
        [(1/raiz3 + 1)/2, (1/raiz3 - 1)/2],
    ])
    positiva_analitica = np.array([[(raiz3 + 1)/2, (raiz3 - 1)/2],
                                  [(raiz3 - 1)/2, (raiz3 + 1)/2]])

    np.testing.assert_allclose(aproximacao, [[1, 1], [0.5, 0.5], [0.5, 0.5]], atol=TOL, rtol=0)
    np.testing.assert_allclose(erro, 1, atol=TOL, rtol=0)
    np.testing.assert_allclose(erro, sigma[1], atol=TOL, rtol=0)
    np.testing.assert_allclose(ortogonal, ortogonal_analitica, atol=TOL, rtol=0)
    np.testing.assert_allclose(positiva, positiva_analitica, atol=TOL, rtol=0)
    np.testing.assert_allclose(ortogonal.T @ ortogonal, np.eye(2), atol=TOL, rtol=0)
    np.testing.assert_allclose(positiva, positiva.T, atol=TOL, rtol=0)
    assert np.all(np.linalg.eigvalsh(positiva) > TOL), "P não é definida positiva."
    np.testing.assert_allclose(ortogonal @ positiva, matriz, atol=TOL, rtol=0)

    print("\nQuestão 3 — parte D")
    print("D.1 — Aproximação de posto 1 =\n", aproximacao)
    print("D.2 — Erro espectral =", erro, "; σ₂ =", sigma[1])
    print("D.3 — O =\n", ortogonal, "\nP =\n", positiva)
    print("D.3 — Erro máximo de reconstrução polar:", np.max(np.abs(ortogonal @ positiva - matriz)))


def main() -> None:
    """Executa as quatro partes da questão."""
    matriz, gram = parte_a()
    autovalores, v = parte_b(matriz, gram)
    u, sigma, v = parte_c(matriz, autovalores, v)
    parte_d(matriz, u, sigma, v)


if __name__ == "__main__":
    main()
