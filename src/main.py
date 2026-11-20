"""Ponto de entrada para as validações das questões do projeto."""

from importlib import import_module


def main():
    pendentes = []
    for numero in range(1, 7):
        print(f"Questão {numero}")
        try:
            import_module(f"questao{numero}").main()
        except NotImplementedError as erro:
            pendentes.append(str(erro))
    if pendentes:
        raise SystemExit("\n".join(pendentes))


if __name__ == "__main__":
    main()
