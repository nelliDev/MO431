"""Validação numérica da questão 5: condicionamento e regressão logística."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PASTA_FIGURAS = Path(__file__).resolve().parent.parent / "figuras"

TOL = 1e-12

# Dataset D: área (dezenas de m²) e idade (anos).
X_BRUTO = np.array(
    [[5.0, 30.0], [7.0, 38.0], [9.0, 40.0], [3.5, 19.0], [8.0, 15.0], [2.0, 35.0]]
)
ROTULOS = np.array([0, 0, 1, 0, 1, 0])


def com_bias(X: np.ndarray) -> np.ndarray:
    """Acrescenta a coluna de uns à esquerda de X."""
    return np.column_stack([np.ones(X.shape[0]), X])


def padronizar(X: np.ndarray) -> np.ndarray:
    """Z-score por coluna, com variância populacional (divide por N)."""
    media = X.mean(axis=0)
    desvio = np.sqrt(((X - media) ** 2).mean(axis=0))
    return (X - media) / desvio


def condicao(M: np.ndarray) -> tuple[float, np.ndarray]:
    """kappa = lambda_max / lambda_min de uma matriz simétrica definida positiva."""
    autovalores = np.linalg.eigvalsh(M)
    assert autovalores[0] > 0, "matriz não é definida positiva"
    return autovalores[-1] / autovalores[0], autovalores


def parte_c2():
    """Confere que D^(-1/2) H D^(-1/2) é a matriz de correlação (diagonal 1)."""
    Xc = X_BRUTO - X_BRUTO.mean(axis=0)
    N = Xc.shape[0]
    H = Xc.T @ Xc / N
    D_meia_inv = np.diag(1.0 / np.sqrt(np.diag(H)))
    H_til = D_meia_inv @ H @ D_meia_inv
    Xt = padronizar(X_BRUTO)
    assert np.allclose(H_til, Xt.T @ Xt / N, atol=TOL)
    assert np.allclose(np.diag(H_til), 1.0, atol=TOL)
    assert np.allclose(H_til, np.corrcoef(X_BRUTO, rowvar=False), atol=TOL)
    print("C2: Hessiana padronizada (correlação de Pearson)")
    print(np.array2string(H_til, precision=6))
    return H_til


def parte_c3():
    """Compara kappa(2 X^T X) bruto e padronizado, ambos com coluna de bias."""
    X = com_bias(X_BRUTO)
    Xt = com_bias(padronizar(X_BRUTO))
    kappa_bruto, lam_bruto = condicao(2 * X.T @ X)
    kappa_pad, lam_pad = condicao(2 * Xt.T @ Xt)
    assert np.isclose(kappa_bruto, np.linalg.cond(2 * X.T @ X), rtol=1e-10)
    assert np.isclose(kappa_pad, np.linalg.cond(2 * Xt.T @ Xt), rtol=1e-10)
    print("C3: número de condição de 2 X^T X (com bias)")
    print(f"  bruto:       autovalores {np.array2string(lam_bruto, precision=6)}  kappa = {kappa_bruto:.6f}")
    print(f"  padronizado: autovalores {np.array2string(lam_pad, precision=6)}  kappa = {kappa_pad:.6f}")
    print(f"  redução: {kappa_bruto / kappa_pad:.2f} vezes")
    return kappa_bruto, kappa_pad


LAMBDA = 0.1
SEMENTE = 431


def sigmoide(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def perda(w: np.ndarray, X: np.ndarray, c: np.ndarray, lam: float = LAMBDA) -> float:
    """Entropia cruzada binária média + lam * ||w||²."""
    y = sigmoide(X @ w)
    ec = -np.mean(c * np.log(y) + (1 - c) * np.log(1 - y))
    return ec + lam * w @ w


def gradiente(w: np.ndarray, X: np.ndarray, c: np.ndarray, lam: float = LAMBDA) -> np.ndarray:
    """(1/N) X^T (y - c) + 2 lam w."""
    return X.T @ (sigmoide(X @ w) - c) / X.shape[0] + 2 * lam * w


def hessiana(w: np.ndarray, X: np.ndarray, lam: float = LAMBDA) -> np.ndarray:
    """(1/N) X^T S X + 2 lam I, com S = diag(y(1 - y))."""
    y = sigmoide(X @ w)
    return (X.T * (y * (1 - y))) @ X / X.shape[0] + 2 * lam * np.eye(X.shape[1])


def constante_l(X: np.ndarray, lam: float = LAMBDA) -> float:
    """Cota superior da Hessiana: lambda_max(X^T X) / (4N) + 2 lam."""
    return np.linalg.eigvalsh(X.T @ X)[-1] / (4 * X.shape[0]) + 2 * lam


def descida_gradiente(X, c, alfa, w0, tol=1e-12, max_iter=1_000_000):
    """Descida do gradiente com passo fixo; para quando ||grad|| < tol."""
    w = w0.copy()
    for k in range(max_iter):
        g = gradiente(w, X, c)
        if np.linalg.norm(g) < tol:
            return w, k
        w = w - alfa * g
    return w, max_iter


def parte_d():
    """Treina a regressão logística regularizada nos dados padronizados."""
    X = com_bias(padronizar(X_BRUTO))
    c = ROTULOS.astype(float)
    L = constante_l(X)
    w0 = np.random.default_rng(SEMENTE).standard_normal(X.shape[1])
    w, iters = descida_gradiente(X, c, 1.0 / L, w0)

    # Conferências: gradiente analítico x diferenças finitas, Hessiana > 2 lam I, ótimo.
    h = 1e-6
    g_num = np.array([(perda(w0 + h * e, X, c) - perda(w0 - h * e, X, c)) / (2 * h) for e in np.eye(3)])
    assert np.allclose(g_num, gradiente(w0, X, c), atol=1e-8)
    H = hessiana(w, X)
    lam_H = np.linalg.eigvalsh(H)
    assert lam_H[0] >= 2 * LAMBDA - TOL and lam_H[-1] <= L + TOL
    assert np.linalg.norm(gradiente(w, X, c)) < 1e-12

    prob = sigmoide(X @ w)
    pred = (prob >= 0.5).astype(int)
    acc = np.mean(pred == ROTULOS)
    print(f"D4: descida do gradiente, lambda = {LAMBDA}, alfa = 1/L = {1 / L:.6f} (L = {L:.6f})")
    print(f"  convergiu em {iters} iterações; ||grad|| < 1e-12; perda = {perda(w, X, c):.12f}")
    print(f"  w_hat (bias, área, idade) = {np.array2string(w, precision=10)}")
    print(f"  autovalores da Hessiana no ótimo: {np.array2string(lam_H, precision=6)} (>= 2 lambda = {2 * LAMBDA})")
    for i, (p_, y_, c_) in enumerate(zip(prob, pred, ROTULOS), 1):
        print(f"  amostra {i}: P(c=1) = {p_:.6f}  previsto {y_}  real {c_}")
    print(f"  acurácia no treino: {acc:.4f} ({int(np.sum(pred == ROTULOS))}/6)")
    return w, prob, acc


def newton(X, c, w0, tol=1e-13, max_iter=100):
    """Método de Newton, usado só como referência para o ótimo L*."""
    w = w0.copy()
    for _ in range(max_iter):
        g = gradiente(w, X, c)
        if np.linalg.norm(g) < tol:
            break
        w = w - np.linalg.solve(hessiana(w, X), g)
    assert np.linalg.norm(gradiente(w, X, c)) < 1e-12
    return w


def trajetoria(X, c, n_iter):
    """GD com alfa = 1/L a partir de w = 0; guarda perda e ||grad|| em cada iteração."""
    alfa = 1.0 / constante_l(X)
    w = np.zeros(X.shape[1])
    perdas, normas = [perda(w, X, c)], [np.linalg.norm(gradiente(w, X, c))]
    for _ in range(n_iter):
        w = w - alfa * gradiente(w, X, c)
        perdas.append(perda(w, X, c))
        normas.append(np.linalg.norm(gradiente(w, X, c)))
    return w, alfa, np.array(perdas), np.array(normas)


def comparacao_bruto_padronizado(n_iter=2000):
    """Dica do enunciado: 2000 iterações de GD nos dados brutos e nos padronizados."""
    c = ROTULOS.astype(float)
    casos = (("bruto", com_bias(X_BRUTO)), ("padronizado", com_bias(padronizar(X_BRUTO))))
    marcos = (0, 10, 100, 500, 1000, 2000)
    resultados = {}
    print(f"Comparação: {n_iter} iterações de GD com alfa = 1/L, a partir de w = 0")
    for nome, X in casos:
        w, alfa, perdas, normas = trajetoria(X, c, n_iter)
        w_otimo = newton(X, c, w)
        perda_otima = perda(w_otimo, X, c)
        assert np.all(np.diff(perdas) <= 1e-15), "a perda deveria cair a cada passo (alfa < 2/L)"
        kappa_H = np.linalg.cond(hessiana(w_otimo, X))
        resultados[nome] = (perdas, normas, perda_otima)
        print(f"  {nome}: alfa = {alfa:.6e}, kappa(Hessiana no ótimo) = {kappa_H:.2f}")
        print(f"    perda final = {perdas[-1]:.10f}   L* = {perda_otima:.10f}   "
              f"L - L* = {perdas[-1] - perda_otima:.3e}   ||grad|| = {normas[-1]:.3e}")
        print(f"    w após {n_iter} iterações = {np.array2string(w, precision=6)}")
        print(f"    w* (Newton)            = {np.array2string(w_otimo, precision=6)}")
        for k in marcos:
            print(f"    k = {k:4d}: perda = {perdas[k]:.10f}  L - L* = {perdas[k] - perda_otima:.3e}  "
                  f"||grad|| = {normas[k]:.3e}")
    figura_trajetorias(resultados)
    return resultados


def figura_trajetorias(resultados):
    """Perda, lacuna até o ótimo e ||grad|| ao longo das iterações, bruto x padronizado."""
    cores = {"bruto": "#c0392b", "padronizado": "#2471a3"}
    fig, eixos = plt.subplots(1, 3, figsize=(13, 3.8))
    for nome, (perdas, normas, perda_otima) in resultados.items():
        k = np.arange(len(perdas))
        lacuna = np.maximum(perdas - perda_otima, 1e-17)
        eixos[0].plot(k, perdas, color=cores[nome], label=nome)
        eixos[0].axhline(perda_otima, color=cores[nome], ls=":", lw=1)
        eixos[1].semilogy(k, lacuna, color=cores[nome], label=nome)
        eixos[2].semilogy(k, np.maximum(normas, 1e-17), color=cores[nome], label=nome)
    eixos[0].set_title(r"Perda $\mathcal{L}(\mathbf{w}_k)$ (pontilhado: $\mathcal{L}^\star$)")
    eixos[1].set_title(r"Lacuna $\mathcal{L}(\mathbf{w}_k)-\mathcal{L}^\star$")
    eixos[2].set_title(r"$\|\nabla\mathcal{L}(\mathbf{w}_k)\|_2$")
    for eixo in eixos:
        eixo.set_xlabel("iteração $k$")
        eixo.grid(True, alpha=0.3)
    eixos[0].legend()
    fig.tight_layout()
    PASTA_FIGURAS.mkdir(exist_ok=True)
    caminho = PASTA_FIGURAS / "q5_trajetorias_gd.png"
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print(f"  figura salva em {caminho}")
    return caminho


def main():
    parte_c2()
    parte_c3()
    parte_d()
    comparacao_bruto_padronizado()


if __name__ == "__main__":
    main()
