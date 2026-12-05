"""Validação numérica da Questão 4: gradientes, Hessiana e regressão Ridge."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TOL = 1e-12
SEMENTE = 431
PASTA_FIGURAS = Path(__file__).resolve().parent.parent / "figuras"

# Matriz-toy B (b3 = b1 + b2), alvo y_B, ponto inicial e parâmetro da Ridge.
B = np.array([
    [2.0, 1.0, 3.0],
    [0.0, 2.0, 2.0],
    [1.0, 0.0, 1.0],
], dtype=np.float64)
Y_B = np.array([5.0, 2.0, 1.0], dtype=np.float64)
BETA_0 = np.array([1.0, 1.0, 1.0], dtype=np.float64)
LAMBDA = 1.0
NUCLEO = np.array([1.0, 1.0, -1.0], dtype=np.float64)  # B n = b1 + b2 - b3 = 0

# Valores obtidos à mão no relatório (frações exatas).
BETA_ESTRELA = np.array([37 / 21, 23 / 21, 0.0])       # solução com beta_3 = 0
BETA_NORMA_MINIMA = np.array([17 / 21, 3 / 21, 20 / 21])
PERDA_MINIMA = 16 / 21
BETA_RIDGE = np.array([31 / 44, 9 / 44, 10 / 11])     # lambda = 1
PERDA_RIDGE_MINIMA = 49 / 22


def perda(beta: np.ndarray) -> float:
    """L(beta) = ||B beta - y||²."""
    r = B @ beta - Y_B
    return float(r @ r)


def gradiente(beta: np.ndarray) -> np.ndarray:
    """∇L(beta) = 2 Bᵀ(B beta - y)."""
    return 2.0 * B.T @ (B @ beta - Y_B)


def hessiana() -> np.ndarray:
    """∇²L = 2 BᵀB, constante em beta."""
    return 2.0 * B.T @ B


def perda_ridge(beta: np.ndarray, lam: float = LAMBDA) -> float:
    """L_lambda(beta) = ||B beta - y||² + lambda ||beta||²."""
    return perda(beta) + lam * float(beta @ beta)


def gradiente_ridge(beta: np.ndarray, lam: float = LAMBDA) -> np.ndarray:
    """∇L_lambda(beta) = 2 Bᵀ(B beta - y) + 2 lambda beta."""
    return gradiente(beta) + 2.0 * lam * beta


def hessiana_ridge(lam: float = LAMBDA) -> np.ndarray:
    """∇²L_lambda = 2 (BᵀB + lambda I)."""
    return 2.0 * (B.T @ B + lam * np.eye(3))


def gradiente_diferenca_finita(f, beta: np.ndarray, h: float) -> np.ndarray:
    """Diferença finita central em cada coordenada: [f(b + h e_j) - f(b - h e_j)] / 2h."""
    g = np.zeros_like(beta)
    for j in range(len(beta)):
        e_j = np.zeros_like(beta)
        e_j[j] = 1.0
        g[j] = (f(beta + h * e_j) - f(beta - h * e_j)) / (2.0 * h)
    return g


def parte_a() -> None:
    """A.4: perda, gradiente e direção de maior descida em beta_0 = (1, 1, 1)."""
    residuo = B @ BETA_0 - Y_B
    grad = gradiente(BETA_0)
    norma = np.linalg.norm(grad)
    u_estrela = -grad / norma

    np.testing.assert_allclose(residuo, [1, 2, 1], atol=TOL, rtol=0)
    np.testing.assert_allclose(perda(BETA_0), 6, atol=TOL, rtol=0)
    np.testing.assert_allclose(grad, [6, 10, 16], atol=TOL, rtol=0)
    np.testing.assert_allclose(norma, 14 * np.sqrt(2), atol=TOL, rtol=0)
    np.testing.assert_allclose(u_estrela, -np.array([3, 5, 8]) / (7 * np.sqrt(2)),
                               atol=TOL, rtol=0)
    np.testing.assert_allclose(grad @ u_estrela, -norma, atol=TOL, rtol=0)

    # Nenhuma direção unitária sorteada desce mais rápido que u* (Cauchy-Schwarz).
    rng = np.random.default_rng(SEMENTE)
    direcoes = rng.normal(size=(10_000, 3))
    direcoes /= np.linalg.norm(direcoes, axis=1, keepdims=True)
    menor = np.min(direcoes @ grad)
    assert menor >= -norma - TOL, "Uma direção desceu mais rápido que u*."

    print("Questão 4 — parte A")
    print("A.4 — r(β₀) =", residuo, "; L(β₀) =", perda(BETA_0))
    print("A.4 — ∇L(β₀) =", grad, f"; ‖∇L(β₀)‖₂ = {norma:.6f} (= 14√2)")
    print("A.4 — u* =", u_estrela, f"; D_u* L(β₀) = {grad @ u_estrela:.6f}")
    print(f"A.4 — Menor D_v L entre 10.000 direções unitárias sorteadas: {menor:.6f}")


def parte_b() -> np.ndarray:
    """B.1-B.2: Jacobiano e regra da cadeia; B.3-B.4: Hessiana e autovalores."""
    residuo = B @ BETA_0 - Y_B

    # B.1 — Jacobiano do resíduo (denominator layout): J[i, j] = ∂r_j/∂beta_i.
    jacobiano = B.T
    h = 1e-6
    jacobiano_numerico = np.zeros((3, 3))
    for i in range(3):
        e_i = np.zeros(3)
        e_i[i] = 1.0
        jacobiano_numerico[i, :] = ((B @ (BETA_0 + h * e_i) - Y_B)
                                    - (B @ (BETA_0 - h * e_i) - Y_B)) / (2 * h)
    np.testing.assert_allclose(jacobiano_numerico, jacobiano, atol=1e-8, rtol=0)

    # B.2 — regra da cadeia: ∇L = J_r ∇_r g, com ∇_r g = 2r.
    np.testing.assert_allclose(jacobiano @ (2 * residuo), gradiente(BETA_0), atol=TOL, rtol=0)

    # B.3 — Hessiana e convexidade: vᵀHv = 2‖Bv‖² ≥ 0.
    H = hessiana()
    np.testing.assert_allclose(H, [[10, 4, 14], [4, 10, 14], [14, 14, 28]], atol=TOL, rtol=0)
    rng = np.random.default_rng(SEMENTE)
    for v in rng.normal(size=(5, 3)):
        np.testing.assert_allclose(v @ H @ v, 2 * np.sum((B @ v) ** 2), atol=1e-10, rtol=0)

    # B.4 — autovalores 0, 6, 42 e autovetor do autovalor nulo na direção de n.
    autovalores, autovetores = np.linalg.eigh(H)
    np.testing.assert_allclose(autovalores, [0, 6, 42], atol=1e-10, rtol=0)
    np.testing.assert_allclose(np.abs(autovetores[:, 0]), np.abs(NUCLEO) / np.sqrt(3),
                               atol=1e-10, rtol=0)

    print("\nQuestão 4 — parte B")
    print("B.1 — J_r = Bᵀ =\n", jacobiano)
    print("B.1 — Erro máximo do Jacobiano numérico:",
          np.max(np.abs(jacobiano_numerico - jacobiano)))
    print("B.2 — J_r (2r) =", jacobiano @ (2 * residuo), "= ∇L(β₀)")
    print("B.3 — ∇²L = 2BᵀB =\n", H)
    print("B.4 — Autovalores de ∇²L:", autovalores)
    print("B.4 — Autovetor do autovalor nulo:", autovetores[:, 0])
    return autovalores


def parte_c() -> None:
    """C.1: núcleo de B; C.2: reta de minimizadores beta* + t n."""
    gram, lado_direito = B.T @ B, B.T @ Y_B
    np.testing.assert_allclose(B @ NUCLEO, 0, atol=TOL, rtol=0)
    np.testing.assert_equal(np.linalg.matrix_rank(B), 2)
    np.testing.assert_allclose(gram, [[5, 2, 7], [2, 5, 7], [7, 7, 14]], atol=TOL, rtol=0)
    np.testing.assert_allclose(lado_direito, [11, 9, 20], atol=TOL, rtol=0)

    # Uma solução das equações normais: fixa beta_3 = 0 e resolve o sistema 2×2.
    beta_12 = np.linalg.solve(gram[:2, :2], lado_direito[:2])
    beta_estrela = np.array([beta_12[0], beta_12[1], 0.0])
    beta_norma_minima, *_ = np.linalg.lstsq(B, Y_B, rcond=None)
    np.testing.assert_allclose(beta_estrela, BETA_ESTRELA, atol=TOL, rtol=0)
    np.testing.assert_allclose(beta_norma_minima, BETA_NORMA_MINIMA, atol=TOL, rtol=0)
    np.testing.assert_allclose(beta_norma_minima, beta_estrela - 20 / 21 * NUCLEO,
                               atol=TOL, rtol=0)
    np.testing.assert_allclose(perda(beta_estrela), PERDA_MINIMA, atol=TOL, rtol=0)

    print("\nQuestão 4 — parte C")
    print("C.1 — n =", NUCLEO, "; B n =", B @ NUCLEO, "; rk(B) = 2")
    print("C.2 — β* (com β₃ = 0) =", beta_estrela)
    print("C.2 — Solução de norma mínima (lstsq) =", beta_norma_minima, "= β* − (20/21) n")
    print(f"C.2 — L* = {perda(beta_estrela):.10f} (= 16/21)")
    print("C.2 — Pontos β* + t n:")
    for t in (-10.0, -2.0, 0.0, 1.0, 2.0, 100.0):
        beta_t = beta_estrela + t * NUCLEO
        np.testing.assert_allclose(gradiente(beta_t), 0, atol=1e-10, rtol=0)
        np.testing.assert_allclose(perda(beta_t), PERDA_MINIMA, atol=1e-10, rtol=0)
        print(f"  t = {t:6.1f}: ‖∇L‖₂ = {np.linalg.norm(gradiente(beta_t)):.3e}, "
              f"L = {perda(beta_t):.12f}")


def parte_d() -> np.ndarray:
    """D: Hessiana da Ridge, autovalores >= 2 lambda e minimizador único."""
    H_ridge = hessiana_ridge()
    autovalores = np.linalg.eigvalsh(H_ridge)
    np.testing.assert_allclose(autovalores, [2, 8, 44], atol=1e-10, rtol=0)
    assert np.all(autovalores >= 2 * LAMBDA - TOL), "Autovalor da Ridge abaixo de 2λ."

    beta_ridge = np.linalg.solve(B.T @ B + LAMBDA * np.eye(3), B.T @ Y_B)
    np.testing.assert_allclose(beta_ridge, BETA_RIDGE, atol=TOL, rtol=0)
    np.testing.assert_allclose(gradiente_ridge(beta_ridge), 0, atol=TOL, rtol=0)
    np.testing.assert_allclose(perda_ridge(beta_ridge), PERDA_RIDGE_MINIMA, atol=TOL, rtol=0)
    np.testing.assert_allclose(perda(beta_ridge), 835 / 968, atol=TOL, rtol=0)
    np.testing.assert_allclose(beta_ridge @ NUCLEO, 0, atol=TOL, rtol=0)

    print("\nQuestão 4 — parte D")
    print(f"D.1 — ∇²L_λ = 2(BᵀB + λI), λ = {LAMBDA:g}:\n", H_ridge)
    print("D.2 — Autovalores de ∇²L_λ:", autovalores, f"(todos ≥ 2λ = {2 * LAMBDA:g})")
    print("D.3 — β_λ =", beta_ridge, "; ∇L_λ(β_λ) =", gradiente_ridge(beta_ridge))
    print(f"D.3 — L(β_λ) = {perda(beta_ridge):.6f} > L* = {PERDA_MINIMA:.6f}; "
          f"L_λ(β_λ) = {perda_ridge(beta_ridge):.6f}; β_λᵀn = {beta_ridge @ NUCLEO:.1e}")
    return beta_ridge


def parte_e(beta_ridge: np.ndarray) -> None:
    """E.1: diferenças finitas e perfis ao longo do vale; E.2: erro em função de h."""
    grad = gradiente(BETA_0)

    # E.1 — gradiente analítico × diferença finita central com h = 1e-5.
    grad_numerico = gradiente_diferenca_finita(perda, BETA_0, h=1e-5)
    np.testing.assert_allclose(grad_numerico, grad, atol=1e-8, rtol=0)

    # E.1 — perfis: L constante no vale e parábola L_λ(β_λ) + λ‖n‖² t² na Ridge.
    t = np.linspace(-2.0, 2.0, 9)
    perfil_vale = np.array([perda(BETA_ESTRELA + ti * NUCLEO) for ti in t])
    perfil_ridge = np.array([perda_ridge(beta_ridge + ti * NUCLEO) for ti in t])
    parabola = PERDA_RIDGE_MINIMA + LAMBDA * (NUCLEO @ NUCLEO) * t**2
    np.testing.assert_allclose(perfil_vale, PERDA_MINIMA, atol=1e-12, rtol=0)
    np.testing.assert_allclose(perfil_ridge, parabola, atol=1e-12, rtol=0)

    dt = 1e-3
    ridge_t = lambda s: perda_ridge(beta_ridge + s * NUCLEO)
    vale_t = lambda s: perda(BETA_ESTRELA + s * NUCLEO)
    curvatura_ridge = (ridge_t(dt) - 2 * ridge_t(0) + ridge_t(-dt)) / dt**2
    curvatura_vale = (vale_t(dt) - 2 * vale_t(0) + vale_t(-dt)) / dt**2
    np.testing.assert_allclose(curvatura_ridge, 2 * LAMBDA * (NUCLEO @ NUCLEO), atol=1e-6, rtol=0)
    np.testing.assert_allclose(curvatura_vale, 0, atol=1e-6, rtol=0)

    print("\nQuestão 4 — parte E")
    print("E.1 — ∇L(β₀) analítico =", grad, "; numérico (h = 1e-5) =", grad_numerico)
    print(f"E.1 — Diferença absoluta máxima: {np.max(np.abs(grad_numerico - grad)):.3e}")
    print("E.1 — Autovalores: 2BᵀB =", np.linalg.eigvalsh(hessiana()),
          "; 2(BᵀB + I) =", np.linalg.eigvalsh(hessiana_ridge()))
    print("E.1 — Perfis ao longo de n:")
    for ti, a, b in zip(t, perfil_vale, perfil_ridge):
        print(f"  t = {ti:5.2f}: L(β* + t n) = {a:.12f}, L_λ(β_λ + t n) = {b:.12f}")
    print(f"E.1 — Variação máxima de L ao longo do vale: {np.ptp(perfil_vale):.3e}")
    print(f"E.1 — Curvatura numérica em t = 0: Ridge = {curvatura_ridge:.6f}; "
          f"mínimos quadrados = {curvatura_vale:.6f}")

    # E.2 — o truncamento é nulo para L quadrática; só o arredondamento aparece.
    passos = np.logspace(-1, -13, 13)
    erros = np.array([
        np.max(np.abs(gradiente_diferenca_finita(perda, BETA_0, h) - grad)) for h in passos
    ])
    print("E.2 — Erro máximo da diferença finita central em função de h:")
    for h, erro in zip(passos, erros):
        print(f"  h = {h:8.1e}: erro = {erro:.3e}")

    figuras(beta_ridge, passos, erros)


def figuras(beta_ridge: np.ndarray, passos: np.ndarray, erros: np.ndarray) -> None:
    """Salva o perfil da perda ao longo do vale e o erro da diferença finita."""
    PASTA_FIGURAS.mkdir(exist_ok=True)
    azul, laranja = "#2a78d6", "#eb6834"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})

    t = np.linspace(-2.0, 2.0, 201)
    perfil_vale = [perda(BETA_ESTRELA + ti * NUCLEO) for ti in t]
    perfil_ridge = [perda_ridge(beta_ridge + ti * NUCLEO) for ti in t]
    fig, eixo = plt.subplots(figsize=(6.0, 3.6))
    eixo.plot(t, perfil_vale, color=azul, lw=2,
              label=r"$L(\beta^* + t\,n)$  (mínimos quadrados)")
    eixo.plot(t, perfil_ridge, color=laranja, lw=2, ls="--",
              label=r"$L_\lambda(\beta_\lambda + t\,n)$  (Ridge, $\lambda = 1$)")
    eixo.set_xlabel(r"$t$ (deslocamento ao longo de $n = (1, 1, -1)^T$)")
    eixo.set_ylabel("perda")
    eixo.grid(True, color="#e5e5e5", lw=0.8)
    eixo.legend(frameon=False, loc="upper center")
    eixo.set_ylim(0, max(perfil_ridge) * 1.25)
    fig.tight_layout()
    caminho = PASTA_FIGURAS / "q4_vale_plano.png"
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print("E.1 — Figura salva em", caminho)

    eps = np.finfo(float).eps
    fig, eixo = plt.subplots(figsize=(6.0, 3.6))
    eixo.loglog(passos, np.where(erros > 0, erros, np.nan), "o-", color=azul, lw=2, ms=6,
                label="erro observado")
    eixo.loglog(passos, eps * perda(BETA_0) / passos, ls=":", color="#6b6b6b", lw=1.5,
                label=r"referência $\epsilon_{\mathrm{maq}}\,L(\beta_0)/h$")
    eixo.invert_xaxis()
    eixo.set_xlabel(r"$h$")
    eixo.set_ylabel(r"$\max_j |\,\mathrm{numérico} - \mathrm{analítico}\,|$")
    eixo.grid(True, which="major", color="#e5e5e5", lw=0.8)
    eixo.legend(frameon=False)
    fig.tight_layout()
    caminho = PASTA_FIGURAS / "q4_diferenca_finita.png"
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print("E.2 — Figura salva em", caminho)


def main() -> None:
    """Executa as cinco partes da questão."""
    parte_a()
    parte_b()
    parte_c()
    beta_ridge = parte_d()
    parte_e(beta_ridge)


if __name__ == "__main__":
    main()
