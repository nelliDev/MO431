"""Questão 6: validações de otimização estocástica e métodos adaptativos."""

from itertools import product
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

TOL = 1e-12
SEMENTE = 431
DESTINO = Path(__file__).resolve().parent.parent / "figuras"
CURVATURA = np.array([100.0, 1.0])
HIPERPARAMETROS = {
    "GD": {"alpha": 2 / 101},
    "Polyak": {"alpha": 0.01, "beta": 0.9},
    "Nesterov": {"alpha": 0.01, "beta": 0.9},
    "RMSProp": {"alpha": 0.01, "beta2": 0.9, "epsilon": 1e-8},
    "Adam": {"alpha": 0.1, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8},
}
REPETICOES_SGD = 200
ALPHA0_E1 = 0.1
GAMMA_E1 = 0.001
ALPHA0_B3 = 0.4


def dados() -> tuple[np.ndarray, np.ndarray]:
    """Padroniza as duas características e acrescenta o intercepto."""
    x = np.array([[5, 30], [7, 38], [9, 40], [3.5, 19], [8, 15], [2, 35]], dtype=float)
    y = np.array([2.5, 3.8, 4.2, 1.9, 4.5, 1.2])
    x = (x - x.mean(axis=0)) / x.std(axis=0)
    return np.column_stack((np.ones(len(x)), x)), y


def gradientes(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Retorna gradientes individuais da perda quadrática 1/2 por amostra."""
    return x * (x @ w - y)[:, None]


def salvar(fig: plt.Figure, nome: str) -> None:
    """Salva e fecha uma figura na pasta do projeto."""
    DESTINO.mkdir(parents=True, exist_ok=True)
    for ax in fig.axes:
        ax.grid(True, which="major", alpha=0.3)
        for eixo, escala in ((ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())):
            if escala == "linear":
                eixo.set_major_formatter(FuncFormatter(lambda valor, _: f"{valor:g}".replace(".", ",")))
    fig.tight_layout()
    fig.savefig(DESTINO / nome, dpi=150)
    plt.close(fig)


def parte_a(x: np.ndarray, y: np.ndarray) -> None:
    """Enumera lotes com reposição e mede seus custos."""
    individuais = gradientes(x, y, np.zeros(x.shape[1]))
    completo = individuais.mean(axis=0)
    sigma2 = np.mean(np.sum((individuais - completo) ** 2, axis=1))
    print("\nA.1–A.2 — Esperança e variância exatas (lotes ordenados com reposição)")
    for b in (1, 2, 3):
        indices = np.array(list(product(range(len(y)), repeat=b)))
        g = individuais[indices].mean(axis=1)
        media = g.mean(axis=0)
        variancia = np.mean(np.sum((g - media) ** 2, axis=1))
        np.testing.assert_allclose(media, completo, atol=TOL, rtol=0)
        np.testing.assert_allclose(variancia, sigma2 / b, atol=TOL, rtol=0)
        print(f"B={b}, lotes={len(indices)}, média={media}, variância={variancia:.9f}")
    print("A.2 — Medianas de cinco medições de tempo, dependentes da máquina")
    rng = np.random.default_rng(SEMENTE)
    repeticoes = 10000
    for b in (1, 2, 6):
        tempos, epocas = [], []
        for _ in range(5):
            inicio = perf_counter()
            for _ in range(repeticoes):
                individuais[rng.integers(0, len(y), size=b)].mean(axis=0)
            tempos.append((perf_counter() - inicio) / repeticoes)
            inicio = perf_counter()
            for _ in range(repeticoes):
                for _ in range(6 // b):
                    individuais[rng.integers(0, len(y), size=b)].mean(axis=0)
            epocas.append((perf_counter() - inicio) / repeticoes)
        print(f"B={b}: variância={sigma2/b:.9f}, iteração={np.median(tempos)*1e6:.2f} µs, "
              f"época={np.median(epocas)*1e6:.2f} µs")


def parte_b(x: np.ndarray, y: np.ndarray) -> None:
    """Executa as verificações das séries e do SGD."""
    series_robbins_monro()
    sgd_robbins_monro(x, y)


def series_robbins_monro() -> None:
    """Examina as séries de Robbins–Monro."""
    ts = np.arange(1, 1_000_001, dtype=float)
    pontos = np.array([1000, 10000, 100000, 1000000])
    print("\nB.1–B.3 — Somas parciais de αₜ=t⁻ᵞ e αₜ²")
    for gamma in (0.4, 0.5, 0.75, 1.0, 1.5):
        soma = np.cumsum(ts ** -gamma)[pontos - 1]
        soma2 = np.cumsum(ts ** (-2 * gamma))[pontos - 1]
        print(f"γ={gamma}: Σα={soma}, {'diverge' if gamma <= 1 else 'converge'}; Σα²={soma2}, {'diverge' if 2*gamma <= 1 else 'converge'}")
        print(f"  Aproximações integrais em T=10⁶: primeira={integral(gamma, 1e6):.6f}, segunda={integral(2*gamma, 1e6):.6f}")
        # Em expoente 1, incrementos de décadas iguais diferem apenas pelo erro de discretização.
        razoes = []
        for expoente in (gamma, 2 * gamma):
            termos = ts ** -expoente
            razoes.append(float(termos[100000:].sum() / termos[10000:100000].sum()))
        divergentes = np.array(razoes) >= 1 - 1e-10
        numericamente_admissivel = bool(divergentes[0] and not divergentes[1])
        assert numericamente_admissivel == (0.5 < gamma <= 1)
        print(f"  Razões de incrementos={razoes}, "
              f"admissível no diagnóstico numérico={numericamente_admissivel}")


def sgd_robbins_monro(x: np.ndarray, y: np.ndarray) -> None:
    """Simula SGD com passos em lei de potência."""
    otimo = np.linalg.lstsq(x, y, rcond=None)[0]
    lambda_min = np.linalg.eigvalsh(x.T @ x / len(y))[0]
    norma_otimo = np.linalg.norm(otimo)
    np.testing.assert_allclose(lambda_min, np.min(np.linalg.eigvalsh(x.T @ x / len(y))), rtol=1e-12, atol=0)
    np.testing.assert_allclose(norma_otimo, np.linalg.norm(np.linalg.solve(x.T @ x, x.T @ y)), rtol=1e-12, atol=0)
    fator = 50000 ** (-ALPHA0_B3 * lambda_min)
    print(f"B.3 — λ_min={lambda_min:.12g}, norma de w*={norma_otimo:.12g}, "
          f"fator de viés={fator:.12g}, escala de viés={fator*norma_otimo:.12g}, "
          f"passo final γ=0.3={ALPHA0_B3/50000**0.3:.12g}")
    fig, ax = plt.subplots()
    for gamma in (0.3, 1.0):
        rng = np.random.default_rng(SEMENTE)
        w = np.zeros(x.shape[1])
        erros = []
        for t in range(1, 50001):
            i = rng.integers(len(y))
            w -= ALPHA0_B3 / t**gamma * x[i] * (x[i] @ w - y[i])
            erros.append(np.linalg.norm(w - otimo))
        ax.loglog(np.arange(1, len(erros) + 1), erros, label=f"γ={gamma}".replace(".", ","), alpha=0.8)
        print(f"B.3 — SGD γ={gamma}: erro final={erros[-1]:.6g}; média das últimas 1000 iterações={np.mean(erros[-1000:]):.6g}")
    ax.set(xlabel="Iteração", ylabel=r"$\|w-w^*\|_2$", title="SGD com passos em lei de potência")
    ax.legend()
    salvar(fig, "q6_robbins_monro.png")


def integral(p: float, t: float) -> float:
    """Calcula a integral de 1 a t de x elevado a -p."""
    return float(np.log(t) if p == 1 else (t ** (1 - p) - 1) / (1 - p))


def otimizar(metodo: str, max_iter: int = 30000, *, alpha: float | None = None) -> dict:
    """Registra a trajetória da quadrática até a tolerância ou o limite."""
    parametros = HIPERPARAMETROS[metodo]
    passo = parametros["alpha"] if alpha is None else alpha
    beta = parametros.get("beta", 0.0)
    w = np.array([10.0, 10.0])
    velocidade = np.zeros(2)
    m = np.zeros(2)
    segundo = np.zeros(2)
    trajetoria, velocidades, gs, taxas = [w.copy()], [], [], []
    for t in range(1, max_iter + 1):
        if np.linalg.norm(w) < 1e-6:
            break
        g = CURVATURA * (w - beta * velocidade if metodo == "Nesterov" else w)
        if metodo == "GD":
            velocidade = passo * g
        elif metodo in ("Polyak", "Nesterov"):
            velocidade = beta * velocidade + passo * g
        elif metodo == "RMSProp":
            beta2 = parametros["beta2"]
            segundo = beta2 * segundo + (1 - beta2) * g**2
            taxa = passo / (np.sqrt(segundo) + parametros["epsilon"])
            velocidade = taxa * g
            taxas.append(taxa.copy())
        elif metodo == "Adam":
            beta1, beta2 = parametros["beta1"], parametros["beta2"]
            m = beta1 * m + (1 - beta1) * g
            segundo = beta2 * segundo + (1 - beta2) * g**2
            velocidade = passo * (m / (1 - beta1**t)) / (
                np.sqrt(segundo / (1 - beta2**t)) + parametros["epsilon"]
            )
        else:
            raise ValueError(metodo)
        gs.append(g.copy())
        velocidades.append(velocidade.copy())
        w = w - velocidade
        trajetoria.append(w.copy())
    return {"trajetoria": np.array(trajetoria), "velocidades": np.array(velocidades),
            "gradientes": np.array(gs), "taxas": np.array(taxas),
            "atingiu": np.linalg.norm(w) < 1e-6}


def parte_c(resultados: dict) -> None:
    """Investiga energia, cancelamento e antecipação de Nesterov."""
    beta, alpha = HIPERPARAMETROS["Polyak"]["beta"], HIPERPARAMETROS["Polyak"]["alpha"]
    poly = resultados["Polyak"]
    traj, vel, g = poly["trajetoria"], poly["velocidades"], poly["gradientes"]
    energia = 0.5 * np.sum(CURVATURA * traj[1:]**2, axis=1) + np.sum(vel**2, axis=1) / (2*alpha)
    fig, ax = plt.subplots()
    ax.semilogy(np.arange(1, len(energia) + 1), energia)
    ax.set(xlabel="Iteração", ylabel="Energia", title="Energia discreta de Polyak")
    salvar(fig, "q6_energia_polyak.png")
    print("\nC.1 — Energia inicial/final:", energia[0], energia[-1])
    razoes = np.divide(np.abs(vel[:50]), alpha * np.abs(g[:50]), out=np.full_like(g[:50], np.nan), where=np.abs(g[:50]) > 1e-14)
    print("C.2 — Médias |vᵢ|/(α|gᵢ|), primeiras 50 iterações:", np.nanmean(razoes, axis=0))
    print("Referências para gradientes alternados/constantes em regime:", 1/1.9, 1/0.1)
    print("As referências são limites de sequências idealizadas, não garantias para esta trajetória.")
    razao_somas = np.abs(vel[:50]).sum(axis=0) / (alpha * np.abs(g[:50]).sum(axis=0))
    raizes = np.roots([1, -(1 + beta - alpha * CURVATURA[0]), beta])
    angulo = abs(np.angle(raizes[0]))
    print("C.2 — Razão de somas nas primeiras 50 iterações:", razao_somas)
    print("C.2 — Raízes da recorrência em w1:", raizes)
    print(f"C.2 — Módulos={np.abs(raizes)}, ângulo={angulo:.12g} rad, "
          f"período={2*np.pi/angulo:.12g} iterações")
    constante = alternada = 0.0
    for t in range(1, 501):
        constante = beta * constante + alpha
        alternada = beta * alternada + alpha * (-1)**t
        np.testing.assert_allclose(constante, alpha * (1-beta**t)/(1-beta), atol=TOL, rtol=0)
        np.testing.assert_allclose(alternada, alpha * ((-1)**t - beta**t)/(1+beta), atol=TOL, rtol=0)
    np.testing.assert_allclose(constante, alpha/(1-beta), atol=TOL, rtol=0)
    np.testing.assert_allclose(abs(alternada), alpha/(1+beta), atol=TOL, rtol=0)
    print("C.2 — Fatores medidos após 500 passos:", abs(alternada)/alpha, constante/alpha)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, passo in zip(axes, (0.01, 0.005)):
        for nome, estilo in (("Polyak", "-"), ("Nesterov", "--")):
            resultado = resultados[nome] if passo == 0.01 else otimizar(nome, alpha=passo)
            caminho = resultado["trajetoria"]
            trocas = np.sum(caminho[:-1] * caminho[1:] < 0, axis=0)
            if passo == 0.01 and nome == "Nesterov":
                assert trocas[0] == 0
            overshoot = max(0.0, -float(caminho[:, 1].min()))
            prefixo = "C.3" if passo == 0.01 else "C.3 controle α=0.005"
            print(f"{prefixo} — {nome}: overshoot w₂={overshoot:.6g}, "
                  f"trocas de sinal (w₁,w₂)={trocas}")
            linha, = ax.plot(caminho[:, 1], estilo, label=nome, linewidth=1)
            minimo = int(np.argmin(caminho[:, 1]))
            ax.scatter(minimo, caminho[minimo, 1], color=linha.get_color(), s=25)
            ax.annotate(f"{nome}: {overshoot:.3f}".replace(".", ","),
                        (minimo, caminho[minimo, 1]), xytext=(78, 2 if nome == "Polyak" else 4),
                        textcoords="data", fontsize=8, color=linha.get_color(),
                        arrowprops={"arrowstyle": "-", "color": linha.get_color(), "lw": 0.7})
        ax.axhline(0, color="black", lw=0.6)
        ax.set(xlim=(0, 150), ylim=(-2, 10.5), xlabel="Atualização", ylabel=r"$w_2$",
               title=r"$\alpha=" + str(passo).replace(".", "{,}") + "$")
        ax.legend()
        ax.grid(True, alpha=0.3)
    salvar(fig, "q6_momento_zoom.png")


def parte_d(resultados: dict) -> None:
    """Verifica RMSProp e os momentos de Adam."""
    taxas = resultados["RMSProp"]["taxas"]
    print("\nD.1 — RMSProp: passos efetivos α/(√v+ε) e razão coordenada 2/1")
    for i in sorted(set([0, 1, 4, 9, 49, 99, len(taxas)-1])):
        if i < len(taxas):
            assert abs(taxas[i, 1]/taxas[i, 0] - 100) < 1e-3
            print(f"t={i+1}: {taxas[i]}, razão={taxas[i, 1]/taxas[i, 0]:.6g}")
    caminho_rms = resultados["RMSProp"]["trajetoria"]
    assert np.max(np.abs(caminho_rms[:, 0] - caminho_rms[:, 1])) < 1e-6
    w0 = caminho_rms[0]
    print("D.1 — Máxima diferença entre coordenadas:",
          np.max(np.abs(caminho_rms[:, 0] - caminho_rms[:, 1])))
    print("D.1 — Condição efetiva inicial:", np.max(np.abs(w0))/np.min(np.abs(w0)),
          ", escala de atualizações:", (np.max(np.abs(w0))-1e-6)/HIPERPARAMETROS["RMSProp"]["alpha"])
    beta1 = HIPERPARAMETROS["Adam"]["beta1"]
    beta2 = HIPERPARAMETROS["Adam"]["beta2"]
    rng = np.random.default_rng(SEMENTE)
    grads = rng.normal(size=(50, 3))
    m = np.zeros(3)
    for t in range(1, 51):
        m = beta1*m + (1-beta1)*grads[t-1]
        fechado = (1-beta1) * np.sum(beta1**np.arange(t-1, -1, -1)[:, None] * grads[:t], axis=0)
        np.testing.assert_allclose(m, fechado, atol=TOL, rtol=0)
    print("D.2 — Recorrência e expansão fechada coincidem para t=1…50.")
    mu, desvio, n = 2.0, 1.0, 10000
    m = np.zeros(n)
    v = np.zeros(n)
    medias, corrigidas, segundas, segundas_corrigidas = [], [], [], []
    for t in range(1, 51):
        g = rng.normal(mu, desvio, size=n)
        m = beta1*m + (1-beta1)*g
        v = beta2*v + (1-beta2)*g*g
        medias.append(m.mean())
        corrigidas.append((m/(1-beta1**t)).mean())
        segundas.append(v.mean())
        segundas_corrigidas.append((v/(1-beta2**t)).mean())
    print("D.2 — Médias Monte Carlo: m, E[m], m̂, E[m̂], v, E[v], v̂, E[v̂]")
    erros_mc = []
    for t in (1, 2, 5, 10, 50):
        esperados = np.array([mu*(1-beta1**t), mu, (mu**2+desvio**2)*(1-beta2**t), mu**2+desvio**2])
        observados = np.array([medias[t-1], corrigidas[t-1], segundas[t-1], segundas_corrigidas[t-1]])
        print(f"t={t}: {medias[t-1]:.5f}, {mu*(1-beta1**t):.5f}, {corrigidas[t-1]:.5f}, {mu:.5f}, "
              f"{segundas[t-1]:.5f}, {(mu**2+desvio**2)*(1-beta2**t):.5f}, {segundas_corrigidas[t-1]:.5f}, {mu**2+desvio**2:.5f}")
        erros_mc.extend(np.abs(observados / esperados - 1))
        np.testing.assert_allclose(observados, esperados, rtol=0.05, atol=TOL)
        print("  Erros relativos (m, m̂, v, v̂):", np.abs(observados / esperados - 1))
    print(f"D.2 — Maior erro relativo Monte Carlo: {max(erros_mc):.12g}, asserções rtol=0.05 passaram.")
    fig, ax = plt.subplots()
    ax.plot(range(1, 51), medias, label="m médio")
    ax.plot(range(1, 51), corrigidas, label="m corrigido médio")
    ax.axhline(mu, color="black", ls="--", label="μ")
    ax.set(xlabel="Iteração", ylabel="Primeiro momento", title="Correção de viés do Adam")
    ax.legend()
    salvar(fig, "q6_vies_adam.png")


def parte_e(x: np.ndarray, y: np.ndarray, resultados: dict) -> None:
    """Executa os experimentos de mini-batch e compara os otimizadores."""
    rng = np.random.default_rng(SEMENTE)
    individuais = gradientes(x, y, np.zeros(x.shape[1]))
    print("\nE.1 — Monte Carlo de 20.000 lotes com reposição")
    erros_variancia = []
    for b in (1, 2, 6):
        g = individuais[rng.integers(0, len(y), size=(20000, b))].mean(axis=1)
        variancia = np.var(g, axis=0).sum()
        exata = np.var(individuais, axis=0).sum()/b
        erros_variancia.append(abs(variancia/exata-1))
        print(f"B={b}: média={g.mean(axis=0)}, gradiente completo={individuais.mean(axis=0)}, "
              f"variância={variancia:.6f}, erro relativo da variância={abs(variancia/exata-1):.2%}")
    assert max(erros_variancia) < 0.05
    print(f"E.1 — Maior erro relativo de variância: {max(erros_variancia):.12g}")
    executar_sgd_minibatch(x, y)
    comparar_metodos(resultados)
    comparar_newton(resultados)


def executar_sgd_minibatch(x: np.ndarray, y: np.ndarray) -> None:
    """Compara SGD por tamanho de lote."""
    otimo = np.linalg.solve(x.T @ x, x.T @ y)
    sigma_otimo = np.var(gradientes(x, y, otimo), axis=0).sum()
    autovalores = np.linalg.eigvalsh(x.T @ x / len(y))
    print("E.1 — Autovalores de XᵀX/N:", autovalores)
    print("E.1 — Intervalo espectral arredondado para fora:",
          [np.floor(100 * autovalores[0]) / 100, np.ceil(100 * autovalores[-1]) / 100])
    print(f"E.1 — σ²(w*)={sigma_otimo:.12g}, repetições={REPETICOES_SGD}, sementes=431+r")
    fig, ax = plt.subplots()
    medias_finais = []
    for b in (1, 2, 6):
        trajetorias = []
        finais = []
        for repeticao in range(REPETICOES_SGD):
            rng = np.random.default_rng(SEMENTE + repeticao)
            w = np.zeros(x.shape[1])
            erros = []
            t = 0
            for epoca in range(200):
                for _ in range(len(y)//b):
                    indices = rng.integers(0, len(y), size=b)
                    g = gradientes(x[indices], y[indices], w).mean(axis=0)
                    w -= ALPHA0_E1/(1 + GAMMA_E1*t) * g
                    t += 1
                erros.append(np.linalg.norm(w-otimo))
            trajetorias.append(erros)
            finais.append(w)
        trajetorias = np.array(trajetorias)
        media, desvio = trajetorias.mean(axis=0), trajetorias.std(axis=0)
        medias_finais.append(media[-1])
        linha, = ax.semilogy(range(1, 201), media, label=f"B={b}")
        ax.fill_between(range(1, 201), np.maximum(media-desvio, 1e-12), media+desvio, color=linha.get_color(), alpha=0.15)
        erro_padrao = trajetorias[:, -1].std(ddof=1) / np.sqrt(REPETICOES_SGD)
        total = 200 * len(y) // b
        w_completo = np.zeros(x.shape[1])
        for t_gd in range(total):
            w_completo -= ALPHA0_E1/(1 + GAMMA_E1*t_gd) * gradientes(x, y, w_completo).mean(axis=0)
        assert np.linalg.norm(w_completo-otimo) < 1e-6
        alpha_final = ALPHA0_E1/(1 + GAMMA_E1*(total-1))
        escala_ruido = alpha_final * sigma_otimo / b
        r_b = (media[-1]**2 + desvio[-1]**2) / escala_ruido
        print(f"E.1 — B={b}: r_B={r_b:.9g}, referência c={0.5:g}")
        print(f"E.1 — B={b}: pesos médios finais={np.mean(finais, axis=0)}, "
              f"distância média={media[-1]:.9g}, desvio={desvio[-1]:.9g}, erro padrão={erro_padrao:.9g}")
        print(f"E.1 controle B={b}: T={total}, erro GD completo={np.linalg.norm(w_completo-otimo):.12g}, "
              f"passo final={alpha_final:.12g}, escala quadrática ruído={escala_ruido:.12g}")
    assert medias_finais[0] > medias_finais[1] > medias_finais[2]
    print("Solução das equações normais:", otimo)
    ax.set(xlabel="Época", ylabel=r"$\|w-w^*\|_2$", title="SGD com mini-batches")
    ax.legend()
    salvar(fig, "q6_sgd_minibatch.png")


def comparar_metodos(resultados: dict) -> None:
    """Compara perdas e trajetórias na quadrática."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    print("\nE.2 — Iterações até ‖w‖₂ < 10⁻⁶ (limite: 30000)")
    cores = {nome: f"C{i}" for i, nome in enumerate(resultados)}
    for nome, resultado in resultados.items():
        caminho = resultado["trajetoria"]
        valores = 0.5 * np.sum(CURVATURA*caminho**2, axis=1)
        axes[0].semilogy(np.maximum(valores, 1e-300), label=nome)
        destino_traj = axes[2] if nome in ("RMSProp", "Adam") else axes[1]
        estilo = "--" if nome in ("Nesterov", "Adam") else "-"
        if nome in ("RMSProp", "Adam"):
            destino_traj.plot(np.linalg.norm(caminho, axis=1), estilo, label=nome, linewidth=1, color=cores[nome])
        else:
            destino_traj.plot(caminho[:, 0], caminho[:, 1], estilo, label=nome, linewidth=1, alpha=0.8, color=cores[nome])
        status = str(len(caminho)-1) if resultado["atingiu"] else f"não atingiu ({len(caminho)-1} iterações)"
        print(f"{nome}: {status}; norma final={np.linalg.norm(caminho[-1]):.6g}")
    axes[0].set(xlabel="Iteração", ylabel="f(w)", title="Perda")
    axes[1].set(xlabel=r"$w_1$", ylabel=r"$w_2$", title="GD e métodos de momento")
    axes[2].set(xlabel="Iteração", ylabel=r"$\|w\|_2$", title="Métodos adaptativos", yscale="log")
    axes[0].legend()
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    axes[2].legend()
    previsao = np.log(1e-6 / np.linalg.norm([10., 10.])) / np.log(99/101)
    assert len(resultados["GD"]["trajetoria"])-1 == int(np.ceil(previsao))
    print(f"E.2 — Previsão GD: quociente={previsao:.12g}, teto={int(np.ceil(previsao))}")
    salvar(fig, "q6_otimizadores.png")


def comparar_newton(resultados: dict) -> None:
    """Compara Newton e Adam."""
    w0 = np.array([10., 10.])
    w_newton = w0 - np.linalg.solve(np.diag(CURVATURA), CURVATURA*w0)
    np.testing.assert_allclose(w_newton, np.zeros(2), atol=TOL, rtol=0)
    print("E.3 — Newton após uma iteração:", w_newton, "; Adam:",
          len(resultados["Adam"]["trajetoria"])-1, "iterações")
    print("Figuras salvas em:", DESTINO.relative_to(Path(__file__).resolve().parent.parent))


def main() -> None:
    """Executa as validações das partes A a E."""
    x, y = dados()
    parte_a(x, y)
    parte_b(x, y)
    resultados = {nome: otimizar(nome) for nome in ("GD", "Polyak", "Nesterov", "RMSProp", "Adam")}
    parte_c(resultados)
    parte_d(resultados)
    parte_e(x, y, resultados)


if __name__ == "__main__":
    main()
