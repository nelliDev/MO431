"""Ponto de entrada para as validações das questões do projeto."""

from importlib import import_module

QUESTOES = [
    ("Questão 1", "questao1"),
    ("Questão 2", "questao2"),
    ("Questão 3", "questao3"),
    ("Questão 4", "questao4"),
    ("Questão 5", "questao5"),
    ("Questão 6", "questao6"),
    ("Questão Bônus", "questao_bonus"),
]


def main():
    pendentes = []
    for titulo, modulo in QUESTOES:
        print(titulo)
        try:
            import_module(modulo).main()
        except NotImplementedError as e:
            pendentes.append(str(e))
    if pendentes:
        raise SystemExit("\n".join(pendentes))


if __name__ == "__main__":
    main()
