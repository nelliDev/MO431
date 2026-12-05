"""Validação numérica da Questão 1: normas, métricas, escala e k-NN."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TOL = 1e-12
PASTA_FIGURAS = Path(__file__).resolve().parent.parent / "figuras"

# Dataset D: colunas (área, idade), alvo de preço e rótulo de perfil.
X = np.array([
    [5.0, 30.0],
    [7.0, 38.0],
    [9.0, 40.0],
    [3.5, 19.0],
    [8.0, 15.0],
    [2.0, 35.0],
], dtype=np.float64)
PRECOS = np.array([2.5, 3.8, 4.2, 1.9, 4.5, 1.2], dtype=np.float64)
ROTULOS = np.array([0, 0, 1, 0, 1, 0], dtype=np.int64)
X_NOVO = np.array([6.0, 20.0], dtype=np.float64)

NORMAS = ("L1", "L2", "Linf")


def distancias(X: np.ndarray, x_novo: np.ndarray) -> dict[str, np.ndarray]:
    """Calcula a distância de cada linha de X até x_novo nas três normas.

    O broadcasting subtrai x_novo de todas as linhas de uma vez, gerando a
    matriz 6×2 dos vetores diferença d_i. Cada norma combina as componentes
    de uma mesma linha, por isso a redução é feita ao longo de axis=1.
    """
    diferencas = X - x_novo
    absolutos = np.abs(diferencas)
    return {
        "L1": np.sum(absolutos, axis=1),
        "L2": np.sqrt(np.sum(diferencas**2, axis=1)),
        "Linf": np.max(absolutos, axis=1),
    }


def ranking(dist: np.ndarray) -> np.ndarray:
    """Devolve os índices das amostras (base 1), da mais próxima à mais distante.

    A ordenação estável mantém a ordem original das amostras em caso de empate.
    """
    return np.argsort(dist, kind="stable") + 1


def parte_a() -> dict[str, np.ndarray]:
    """A.1: tabela de distâncias e ranking de vizinhança em cada norma."""
    dist = distancias(X, X_NOVO)
    diferencas = X - X_NOVO

    # Exemplo resolvido à mão (amostra 1): d_1 = (-1, 10).
    np.testing.assert_allclose(diferencas[0], [-1, 10], atol=TOL, rtol=0)
    np.testing.assert_allclose(dist["L1"][0], 11, atol=TOL, rtol=0)
    np.testing.assert_allclose(dist["L2"][0], np.sqrt(101), atol=TOL, rtol=0)
    np.testing.assert_allclose(dist["Linf"][0], 10, atol=TOL, rtol=0)

    # Conferência independente: a norma do NumPy aplicada linha a linha.
    for nome, ordem in zip(NORMAS, (1, 2, np.inf)):
        referencia = np.linalg.norm(diferencas, ord=ordem, axis=1)
        np.testing.assert_allclose(dist[nome], referencia, atol=TOL, rtol=0)

    print("Questão 1 — parte A.1")
    print("x_novo =", X_NOVO)
    print(f"{'i':>2} {'d_i':>14} {'L1':>8} {'L2²':>8} {'L2':>9} {'Linf':>6}")
    for i, d in enumerate(diferencas):
        print(
            f"{i + 1:>2} {f'({d[0]:g}, {d[1]:g})':>14} {dist['L1'][i]:>8.2f} "
            f"{np.sum(d**2):>8.2f} {dist['L2'][i]:>9.4f} {dist['Linf'][i]:>6.2f}"
        )
    print("Ranking (amostras da mais próxima à mais distante):")
    for nome in NORMAS:
        print(f"  {nome:>4}: {ranking(dist[nome])}")
    return dist


def figura_bola_l2(raio: float = 5.0) -> Path:
    """A.2: desenha a mesma bola L2 de raio `raio` em duas escalas de eixo.

    À esquerda, nas unidades da tabela e com aspecto 1:1, a bola é um círculo.
    À direita, cada eixo é medido como fração da amplitude (máximo − mínimo)
    do atributo, e a mesma bola é redesenhada nessa escala.
    """
    minimo, maximo = X.min(axis=0), X.max(axis=0)
    amplitude = maximo - minimo
    angulos = np.linspace(0, 2 * np.pi, 400)
    bola = X_NOVO + raio * np.column_stack([np.cos(angulos), np.sin(angulos)])

    fig, eixos = plt.subplots(1, 2, figsize=(12, 6))
    paineis = (
        (eixos[0], lambda p: p, "Unidades da tabela (aspecto 1:1)",
         "Área (dezenas de m²)", "Idade (anos)"),
        (eixos[1], lambda p: (p - minimo) / amplitude, "(valor − mínimo) / amplitude",
         "Área: 0 = mínimo (2), 1 = máximo (9)", "Idade: 0 = mínimo (15), 1 = máximo (40)"),
    )
    cores = np.where(ROTULOS == 1, "tab:orange", "tab:blue")
    for eixo, escala, titulo, rotulo_x, rotulo_y in paineis:
        pontos, centro, contorno = escala(X), escala(X_NOVO), escala(bola)
        canto_min, canto_max = escala(minimo), escala(maximo)
        eixo.add_patch(plt.Rectangle(
            canto_min, *(canto_max - canto_min), fill=False, linestyle="--",
            color="gray", label="retângulo mínimo–máximo dos dados",
        ))
        eixo.fill(contorno[:, 0], contorno[:, 1], alpha=0.15, color="tab:green")
        eixo.plot(contorno[:, 0], contorno[:, 1], color="tab:green",
                  label=f"bola L2, r = {raio:g}")
        eixo.scatter(pontos[:, 0], pontos[:, 1], c=cores, s=60, zorder=3)
        for i, (px, py) in enumerate(pontos, start=1):
            eixo.annotate(str(i), (px, py), textcoords="offset points", xytext=(6, 6))
        eixo.scatter(*centro, marker="*", s=250, color="black", zorder=4, label="x_novo")
        eixo.set_aspect("equal")
        eixo.set_title(titulo)
        eixo.set_xlabel(rotulo_x)
        eixo.set_ylabel(rotulo_y)
        eixo.grid(True, alpha=0.3)
    eixos[0].scatter([], [], color="tab:blue", label="classe 0")
    eixos[0].scatter([], [], color="tab:orange", label="classe 1")
    fig.legend(*eixos[0].get_legend_handles_labels(), loc="lower center", ncol=5)
    fig.tight_layout(rect=(0, 0.06, 1, 1))

    caminho = PASTA_FIGURAS / "q1_bola_l2.png"
    caminho.parent.mkdir(exist_ok=True)
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print("Questão 1 — parte A.2: figura salva em", caminho)
    return caminho


def knn_prever(dist: np.ndarray, k: int) -> tuple[int, float, np.ndarray]:
    """Prevê a classe (voto majoritário) e o preço (média) com os k vizinhos.

    Os vizinhos são os k primeiros do ranking das distâncias. O voto usa a
    contagem de cada rótulo; com rótulos binários e k ímpar não há empate.
    """
    if k % 2 == 0:
        raise ValueError("Use k ímpar: o voto binário pode empatar com k par.")
    vizinhos = ranking(dist)[:k] - 1  # índices base 0
    classe = int(np.argmax(np.bincount(ROTULOS[vizinhos], minlength=2)))
    preco = float(np.mean(PRECOS[vizinhos]))
    return classe, preco, vizinhos + 1


def parte_b(dist: dict[str, np.ndarray]) -> None:
    """B.1: classificação com k = 1 e k = 3 e regressão com k = 3 (distância L2)."""
    classe_1, _, vizinhos_1 = knn_prever(dist["L2"], k=1)
    classe_3, preco_3, vizinhos_3 = knn_prever(dist["L2"], k=3)

    # Valores obtidos à mão a partir do ranking L2: 4, 5, 1, 6, 2, 3.
    np.testing.assert_array_equal(vizinhos_1, [4])
    np.testing.assert_array_equal(vizinhos_3, [4, 5, 1])
    assert classe_1 == 0 and classe_3 == 0
    np.testing.assert_allclose(preco_3, (1.9 + 4.5 + 2.5) / 3, atol=TOL, rtol=0)

    print("Questão 1 — parte B.1 (distância L2, sem padronização)")
    print(f"  k = 1: vizinho {vizinhos_1}, classe prevista = {classe_1}")
    print(f"  k = 3: vizinhos {vizinhos_3}, classes {ROTULOS[vizinhos_3 - 1]}, "
          f"classe prevista = {classe_3}")
    print(f"  k = 3: preços {PRECOS[vizinhos_3 - 1]}, preço estimado = {preco_3:.4f}")


def main():
    dist = parte_a()
    figura_bola_l2()
    parte_b(dist)
    raise NotImplementedError("Questão 1: parte B.2 pendente (discussão no relatório).")


if __name__ == "__main__":
    main()
