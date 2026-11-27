"""Validação numérica da Questão Bônus: subgradientes, operador proximal, ISTA e FISTA."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TOL = 1e-12
SEMENTE = 431
PASTA_FIGURAS = Path(__file__).resolve().parent.parent / "figuras"

# Problema sintético do enunciado: N = 50, d = 10, suporte verdadeiro {1, 2, 3}.
N, D = 50, 10
W_VERDADEIRO = np.array([3.0, -2.0, 1.5, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64)
SIGMA_RUIDO = 0.5      # desvio-padrão do ruído gaussiano em y (escolha nossa)
LAMBDA = 10.0          # peso da penalidade l1 (justificado no relatório)
LAMBDAS_CAMINHO = (1.0, 2.0, 5.0, 10.0, 20.0)
ITERACOES = 500


# ---------------------------------------------------------------------------
# Operadores
# ---------------------------------------------------------------------------
def soft_thresholding(v: np.ndarray, limiar: float) -> np.ndarray:
    """S_limiar(v)_i = sign(v_i) max(|v_i| - limiar, 0), coordenada a coordenada."""
    return np.sign(v) * np.maximum(np.abs(v) - limiar, 0.0)


def prox_l2(v: np.ndarray, gamma: float, lam: float) -> np.ndarray:
    """prox de (lam/2)||w||², para contraste: v / (1 + gamma lam)."""
    return v / (1.0 + gamma * lam)


def subdiferencial_abs(x: float) -> tuple[float, float]:
    """∂|x| como intervalo [a, b]: {1} se x > 0, [-1, 1] se x = 0, {-1} se x < 0."""
    if x > 0:
        return (1.0, 1.0)
    if x < 0:
        return (-1.0, -1.0)
    return (-1.0, 1.0)


# ---------------------------------------------------------------------------
# Problema composto F = f + g
# ---------------------------------------------------------------------------
def gerar_dados() -> tuple[np.ndarray, np.ndarray]:
    """X com entradas N(0, 1) e y = X w_verdadeiro + ruído N(0, sigma²)."""
    rng = np.random.default_rng(SEMENTE)
    X = rng.standard_normal((N, D))
    y = X @ W_VERDADEIRO + SIGMA_RUIDO * rng.standard_normal(N)
    return X, y


def objetivo(w: np.ndarray, X: np.ndarray, y: np.ndarray, lam: float) -> float:
    """F(w) = ½||Xw - y||² + lam ||w||₁."""
    r = X @ w - y
    return float(0.5 * r @ r + lam * np.sum(np.abs(w)))


def ista(X: np.ndarray, y: np.ndarray, lam: float, iteracoes: int) -> tuple[np.ndarray, list]:
    """w_{t+1} = S_{lam/L}(w_t - (1/L) Xᵀ(X w_t - y)), partindo de w_0 = 0."""
    L = np.max(np.linalg.eigvalsh(X.T @ X))
    w = np.zeros(X.shape[1])
    historico = [w.copy()]
    for _ in range(iteracoes):
        w = soft_thresholding(w - X.T @ (X @ w - y) / L, lam / L)
        historico.append(w.copy())
    return w, historico


def fista(X: np.ndarray, y: np.ndarray, lam: float, iteracoes: int) -> tuple[np.ndarray, list]:
    """FISTA na forma da Aula 14: y_k = w_k + (k-1)/(k+2) (w_k - w_{k-1})."""
    L = np.max(np.linalg.eigvalsh(X.T @ X))
    w = np.zeros(X.shape[1])
    w_anterior = w.copy()
    historico = [w.copy()]
    for k in range(1, iteracoes + 1):
        ponto = w + (k - 1) / (k + 2) * (w - w_anterior)
        w_anterior = w
        w = soft_thresholding(ponto - X.T @ (X @ ponto - y) / L, lam / L)
        historico.append(w.copy())
    return w, historico


def residuo_kkt(w: np.ndarray, X: np.ndarray, y: np.ndarray, lam: float) -> float:
    """Distância de 0 a ∇f(w) + ∂g(w), coordenada a coordenada (norma infinito).

    Com c = -∇f(w) = Xᵀ(y - Xw), a condição 0 ∈ ∇f(w) + lam ∂||w||₁ exige
    c_j = lam sign(w_j) se w_j ≠ 0 e |c_j| ≤ lam se w_j = 0.
    """
    c = X.T @ (y - X @ w)
    ativo = w != 0
    violacao = np.zeros_like(w)
    violacao[ativo] = np.abs(c[ativo] - lam * np.sign(w[ativo]))
    violacao[~ativo] = np.maximum(np.abs(c[~ativo]) - lam, 0.0)
    return float(np.max(violacao))


# ---------------------------------------------------------------------------
# Partes da questão
# ---------------------------------------------------------------------------
def parte_1() -> None:
    """Subgradientes de |x| e otimalidade de Fermat em um exemplo 1D."""
    rng = np.random.default_rng(SEMENTE)
    u = rng.uniform(-5, 5, size=10_000)
    print("Questão Bônus — parte 1")
    for x in (2.0, 0.0, -2.0):
        a, b = subdiferencial_abs(x)
        # Todo g em [a, b] satisfaz |u| >= |x| + g (u - x) para todo u.
        for g in np.linspace(a, b, 5):
            assert np.all(np.abs(u) >= abs(x) + g * (u - x) - TOL), "Desigualdade violada."
        # Um g fora do intervalo falha para algum u.
        for g in (a - 0.1, b + 0.1):
            assert np.any(np.abs(u) < abs(x) + g * (u - x)), "g fora de ∂|x| passou no teste."
        print(f"1 — ∂|{x:+.0f}| = [{a:+.0f}, {b:+.0f}]: desigualdade do subgradiente "
              "vale para g dentro e falha para g fora")

    # Fermat: min_w ½(w - v)² + lam |w| com v = 0,3 e lam = 1 tem w* = 0,
    # porque 0 ∈ (0 - v) + lam [-1, 1] = [-1,3; 0,7].
    v, lam = 0.3, 1.0
    a, b = subdiferencial_abs(0.0)
    assert (0.0 - v) + lam * a <= 0 <= (0.0 - v) + lam * b
    grade = np.linspace(-2, 2, 400_001)
    w_grade = grade[np.argmin(0.5 * (grade - v) ** 2 + lam * np.abs(grade))]
    np.testing.assert_allclose(w_grade, 0.0, atol=1e-5, rtol=0)
    print("1 — Fermat: 0 ∈ ∇f(0) + ∂g(0) para v = 0,3 e λ = 1; busca em grade dá w* =",
          w_grade)


def parte_2() -> None:
    """Prox da norma l1: separabilidade, soft-thresholding e zona morta."""
    rng = np.random.default_rng(SEMENTE)
    gamma, lam = 0.5, 2.0
    limiar = gamma * lam
    grade = np.linspace(-6, 6, 1_200_001)  # passo 1e-5

    # Em 1D, o argmin por busca em grade coincide com o soft-thresholding.
    for v in (-3.0, -1.0, -0.4, 0.0, 0.7, 1.0, 2.5):
        objetivo_1d = lam * np.abs(grade) + (grade - v) ** 2 / (2 * gamma)
        z_grade = grade[np.argmin(objetivo_1d)]
        np.testing.assert_allclose(z_grade, soft_thresholding(np.array([v]), limiar)[0],
                                   atol=1e-5, rtol=0)

    # Separabilidade em d = 4: o objetivo é a soma de termos 1D independentes,
    # então nenhum ponto sorteado vence o prox calculado coordenada a coordenada.
    v = rng.normal(scale=2.0, size=4)
    prox = soft_thresholding(v, limiar)
    valor = lambda w: lam * np.sum(np.abs(w)) + np.sum((w - v) ** 2) / (2 * gamma)
    candidatos = prox + rng.normal(scale=0.5, size=(20_000, 4))
    assert np.all([valor(c) >= valor(prox) - TOL for c in candidatos]), "prox não é ótimo."

    # Zona morta: |v_i| <= gamma lam => S(v_i) = 0 exatamente; o prox l2 nunca zera.
    v_morta = np.linspace(-limiar, limiar, 101)
    np.testing.assert_array_equal(soft_thresholding(v_morta, limiar), 0.0)
    assert np.all(prox_l2(v_morta[v_morta != 0], gamma, lam) != 0)

    print("\nQuestão Bônus — parte 2")
    print(f"2 — γ = {gamma}, λ = {lam}, limiar γλ = {limiar}")
    print("2 — v =", v, "\n    prox_γg(v) = S_γλ(v) =", prox)
    print("2 — Busca em grade 1D coincide com S_γλ (erro ≤ 1e-5) para 7 valores de v")
    print("2 — Nenhum dos 20.000 pontos sorteados em R⁴ tem objetivo menor que o prox")
    print(f"2 — Os 101 valores com |v| ≤ {limiar} vão exatamente a zero; o prox l2 não zera nenhum")


def parte_3(X: np.ndarray, y: np.ndarray) -> float:
    """L_f = λ_max(XᵀX), majorante quadrático e passo do ISTA."""
    autovalores = np.linalg.eigvalsh(X.T @ X)
    L, mu = autovalores[-1], autovalores[0]
    f = lambda w: 0.5 * float(np.sum((X @ w - y) ** 2))
    grad = lambda w: X.T @ (X @ w - y)

    # Majorante: f(u) <= f(w) + ∇f(w)ᵀ(u - w) + (L/2)||u - w||² (q5-majorante).
    rng = np.random.default_rng(SEMENTE)
    for _ in range(1000):
        w, u = rng.normal(size=(2, D)) * 3
        assert f(u) <= f(w) + grad(w) @ (u - w) + L / 2 * np.sum((u - w) ** 2) + 1e-9

    # O passo ISTA é o argmin do majorante + g: confere em uma coordenada por grade.
    lam = LAMBDA
    w = rng.normal(size=D)
    passo = soft_thresholding(w - grad(w) / L, lam / L)
    grade = np.linspace(-5, 5, 1_000_001)
    for j in range(3):
        q = grad(w)[j] * (grade - w[j]) + L / 2 * (grade - w[j]) ** 2 + lam * np.abs(grade)
        np.testing.assert_allclose(grade[np.argmin(q)], passo[j], atol=1e-5, rtol=0)

    print("\nQuestão Bônus — parte 3")
    print(f"3 — L_f = λ_max(XᵀX) = {L:.6f}; λ_min(XᵀX) = {mu:.6f}; κ = {L / mu:.4f}")
    print("3 — Majorante quadrático verificado em 1.000 pares sorteados")
    print("3 — Passo ISTA = argmin do majorante + g (conferido por grade em 3 coordenadas)")
    return L


def parte_4(X: np.ndarray, y: np.ndarray, L: float) -> None:
    """Experimento: ISTA e FISTA recuperam o suporte esparso."""
    # Solução de referência w* e F*: muitas iterações de FISTA, certificada por KKT.
    w_ref, _ = fista(X, y, LAMBDA, 20_000)
    F_ref = objetivo(w_ref, X, y, LAMBDA)
    assert residuo_kkt(w_ref, X, y, LAMBDA) < 1e-9, "Referência não satisfaz KKT."

    w_ista, hist_ista = ista(X, y, LAMBDA, ITERACOES)
    w_fista, hist_fista = fista(X, y, LAMBDA, ITERACOES)
    w_mq = np.linalg.solve(X.T @ X, X.T @ y)
    w_ridge = np.linalg.solve(X.T @ X + LAMBDA * np.eye(D), X.T @ y)

    suporte_verdadeiro = np.flatnonzero(W_VERDADEIRO)
    suporte_ista = np.flatnonzero(w_ista)
    np.testing.assert_array_equal(suporte_ista, suporte_verdadeiro)
    np.testing.assert_array_equal(np.flatnonzero(w_fista), suporte_verdadeiro)
    assert np.all(w_ista[3:] == 0.0), "Algum atributo ruidoso não foi zerado."
    assert np.all(np.sign(w_ista[:3]) == np.sign(W_VERDADEIRO[:3])), "Sinal errado."
    assert residuo_kkt(w_ista, X, y, LAMBDA) < 1e-9, "ISTA não convergiu (KKT)."
    np.testing.assert_allclose(w_ista, w_ref, atol=1e-10, rtol=0)
    assert np.all(w_mq != 0) and np.all(w_ridge != 0), "MQ/Ridge zeraram algum peso."

    # Iteração a partir da qual o suporte do ISTA não muda mais.
    suportes = [tuple(np.flatnonzero(w)) for w in hist_ista]
    identificacao = next(k for k in range(len(suportes))
                         if all(s == tuple(suporte_verdadeiro) for s in suportes[k:]))

    # Taxas: F(w_k) - F* contra as cotas O(1/k) e O(1/k²).
    excesso_ista = np.array([objetivo(w, X, y, LAMBDA) - F_ref for w in hist_ista])
    excesso_fista = np.array([objetivo(w, X, y, LAMBDA) - F_ref for w in hist_fista])
    k = np.arange(1, ITERACOES + 1)
    R2 = float(np.sum(w_ref**2))  # ||w_0 - w*||² com w_0 = 0
    cota_ista = L * R2 / (2 * k)
    cota_fista = 2 * L * R2 / (k + 1) ** 2
    assert np.all(excesso_ista[1:] <= cota_ista + 1e-9), "ISTA violou a cota O(1/k)."
    assert np.all(excesso_fista[1:] <= cota_fista + 1e-9), "FISTA violou a cota O(1/k²)."

    # Margem de KKT nos atributos nulos: |c_j| / λ < 1 com folga.
    correlacao = X.T @ (y - X @ w_ista)
    margem = np.abs(correlacao[3:]) / LAMBDA

    # Forma fechada no suporte S: X_Sᵀ(y - X_S w_S) = λ s  =>  w_S = (X_SᵀX_S)⁻¹(X_Sᵀy - λ s).
    X_S = X[:, suporte_verdadeiro]
    sinais = np.sign(w_ista[suporte_verdadeiro])
    w_S_fechado = np.linalg.solve(X_S.T @ X_S, X_S.T @ y - LAMBDA * sinais)
    w_S_mq = np.linalg.solve(X_S.T @ X_S, X_S.T @ y)
    np.testing.assert_allclose(w_ista[suporte_verdadeiro], w_S_fechado, atol=1e-10, rtol=0)

    print("\nQuestão Bônus — parte 4")
    print(f"4 — N = {N}, d = {D}, σ = {SIGMA_RUIDO}, λ = {LAMBDA}, semente {SEMENTE}")
    print("4 — w_verdadeiro =", W_VERDADEIRO)
    print("4 — w_ISTA       =", np.round(w_ista, 6))
    print("4 — w_FISTA      =", np.round(w_fista, 6))
    print("4 — w_MQ         =", np.round(w_mq, 4))
    print("4 — w_Ridge      =", np.round(w_ridge, 4))
    print(f"4 — Suporte recuperado (índices de 0): {suporte_ista}; "
          f"atributos 4–10 exatamente zero: {np.all(w_ista[3:] == 0.0)}")
    print(f"4 — Suporte estável a partir da iteração {identificacao} do ISTA")
    print(f"4 — Resíduo KKT do ISTA: {residuo_kkt(w_ista, X, y, LAMBDA):.2e}; "
          f"|c_j|/λ nos nulos: máx {margem.max():.4f}")
    print("4 — Forma fechada no suporte (X_SᵀX_S)⁻¹(X_Sᵀy − λs) =", w_S_fechado)
    print("4 — MQ restrito ao suporte (X_SᵀX_S)⁻¹X_Sᵀy        =", w_S_mq,
          "→ encolhimento =", w_S_mq - w_S_fechado)
    print(f"4 — F* = {F_ref:.10f}")
    for t in (1, 5, 10, 20, 50):
        print(f"  k = {t:3d}: F−F* ISTA = {excesso_ista[t]:.3e} (cota {cota_ista[t - 1]:.3e}), "
              f"FISTA = {excesso_fista[t]:.3e} (cota {cota_fista[t - 1]:.3e})")

    print("4 — Caminho de regularização (ISTA, 500 iterações):")
    for lam in LAMBDAS_CAMINHO:
        w_lam, _ = ista(X, y, lam, ITERACOES)
        print(f"  λ = {lam:5.1f}: suporte {np.flatnonzero(w_lam)}, "
              f"w₁..₃ = {np.round(w_lam[:3], 4)}")

    figuras(w_ista, w_mq, excesso_ista, excesso_fista, cota_ista, cota_fista)


def figuras(w_ista, w_mq, excesso_ista, excesso_fista, cota_ista, cota_fista) -> None:
    """Salva as três figuras da questão em figuras/."""
    PASTA_FIGURAS.mkdir(exist_ok=True)
    azul, laranja, aqua, cinza = "#2a78d6", "#eb6834", "#1baf7a", "#6b6b6b"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})

    # Figura 1 — prox l1 (soft-thresholding) versus prox l2.
    v = np.linspace(-3, 3, 601)
    fig, eixo = plt.subplots(figsize=(6.0, 3.6))
    eixo.plot(v, v, color=cinza, lw=1, ls=":", label="identidade")
    eixo.plot(v, soft_thresholding(v, 1.0), color=azul, lw=2,
              label=r"$\mathcal{S}_{\gamma\lambda}(v)$ (prox $\ell_1$)")
    eixo.plot(v, prox_l2(v, 1.0, 1.0), color=laranja, lw=2, ls="--",
              label=r"$v/(1+\gamma\lambda)$ (prox $\ell_2$)")
    eixo.axvspan(-1, 1, color=azul, alpha=0.08, lw=0)
    eixo.set_xlabel(r"$v$  (com $\gamma\lambda = 1$; faixa sombreada: zona morta)")
    eixo.set_ylabel(r"$\mathrm{prox}(v)$")
    eixo.grid(True, color="#e5e5e5", lw=0.8)
    eixo.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    caminho = PASTA_FIGURAS / "bonus_prox.png"
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print("4 — Figura salva em", caminho)

    # Figura 2 — convergência F(w_k) - F*.
    k = np.arange(1, len(excesso_ista))

    def ate_precisao(excesso: np.ndarray) -> np.ndarray:
        """Mostra a curva só até ela atingir a precisão da máquina (~1e-13 em F ≈ 70)."""
        serie = excesso[1:].astype(float)
        abaixo = np.flatnonzero(serie < 1e-13)
        if abaixo.size:
            serie[abaixo[0] + 1:] = np.nan
            serie[abaixo[0]] = 1e-13
        return serie

    fig, eixo = plt.subplots(figsize=(6.0, 3.6))
    eixo.semilogy(k, ate_precisao(excesso_ista), color=azul, lw=2, label="ISTA")
    eixo.semilogy(k, ate_precisao(excesso_fista), color=laranja, lw=2, label="FISTA")
    eixo.semilogy(k, cota_ista, color=azul, lw=1, ls=":", label=r"cota ISTA $L R^2/(2k)$")
    eixo.semilogy(k, cota_fista, color=laranja, lw=1, ls=":",
                  label=r"cota FISTA $2LR^2/(k+1)^2$")
    eixo.set_xlim(0, 60)
    eixo.set_ylim(1e-14, 1e5)
    eixo.set_xlabel("iteração $k$")
    eixo.set_ylabel(r"$F(\mathbf{w}_k) - F^\star$")
    eixo.grid(True, which="major", color="#e5e5e5", lw=0.8)
    eixo.legend(frameon=False, ncol=2, loc="upper right")
    fig.tight_layout()
    caminho = PASTA_FIGURAS / "bonus_convergencia.png"
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print("4 — Figura salva em", caminho)

    # Figura 3 — coeficientes: verdadeiro, mínimos quadrados e Lasso (ISTA).
    indices = np.arange(1, D + 1)
    largura = 0.27
    fig, eixo = plt.subplots(figsize=(6.0, 3.6))
    eixo.bar(indices - largura, W_VERDADEIRO, largura, color=cinza, label="verdadeiro")
    eixo.bar(indices, w_mq, largura, color=laranja, label="mínimos quadrados")
    eixo.bar(indices + largura, w_ista, largura, color=aqua, label=r"Lasso (ISTA, $\lambda=10$)")
    eixo.axhline(0, color="#999999", lw=0.8)
    eixo.set_xticks(indices)
    eixo.set_xlabel("índice do atributo $j$")
    eixo.set_ylabel("$w_j$")
    eixo.grid(True, axis="y", color="#e5e5e5", lw=0.8)
    eixo.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    caminho = PASTA_FIGURAS / "bonus_coeficientes.png"
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print("4 — Figura salva em", caminho)


def main() -> None:
    """Executa as quatro partes da questão bônus."""
    parte_1()
    parte_2()
    X, y = gerar_dados()
    L = parte_3(X, y)
    parte_4(X, y, L)


if __name__ == "__main__":
    main()
