# MO431 — Projeto final

Repositório do projeto final de **Álgebra Linear e Otimização para Aprendizado de Máquina**, oferecida pelo Instituto de Computação da Unicamp no segundo semestre de 2026.

O trabalho reúne demonstrações matemáticas e validações numéricas sobre álgebra linear, regressão e otimização. O [enunciado oficial](https://www.ic.unicamp.br/mraimundo/teaching/optimization-linear-algebra/projeto.html) contém todas as questões e os critérios de avaliação.

**Entrega:** 30 de novembro de 2026, às 23h59, no horário de Brasília. A equipe deve ter dois ou três integrantes.

## Integrantes

| Nome | RA |
| --- | --- |
| João Deltregia Martinelli | 248342 |
| Michel Pereira Fernandes | 173766 |
| Pedro Benetton | 185566 |

## Organização

```text
.
├── src/                                  # Validações numéricas
│   ├── main.py                           # Executa as questões
│   └── questao1.py ... questao6.py       # Uma questão por arquivo
│   └── questao_bonus.py
├── relatorio/                            # Fontes do relatório técnico
├── figuras/                              # Gráficos usados no relatório
├── projeto_guia_algebra_otimizacao.ipynb # Notebook fornecido pelo professor
├── pyproject.toml                        # Dependências do projeto
├── uv.lock                               # Versões fixadas das dependências
└── .python-version                       # Versão do Python
```

Os arquivos `src/main.py` e `src/questaoN.py` seguem os caminhos indicados no enunciado. O notebook é um material de apoio; suas células devem ser examinadas e completadas pela equipe.

## Preparação do ambiente

É necessário ter o [uv](https://docs.astral.sh/uv/getting-started/installation/) instalado. Na raiz do repositório, execute:

```bash
uv sync
```

O projeto usa Python 3.12. O uv instala o interpretador, se necessário, e configura o ambiente a partir do arquivo `uv.lock`.

## Execução

Para executar todas as validações:

```bash
uv run python src/main.py
```

Para executar uma questão individualmente, troque o número no comando:

```bash
uv run python src/questao1.py
```

**Situação atual:** as validações ainda não foram implementadas. Os scripts informam quais questões estão pendentes e retornam erro até que sejam concluídas.

Use NumPy nas rotinas de cálculo e nos algoritmos, e Matplotlib para gerar gráficos. Fixe uma semente nos experimentos aleatórios e registre as condições necessárias para reproduzir os resultados.

## Relatório e entrega

O modelo LaTeX está em `relatorio/relatorio.tex`, com uma seção para cada questão em `relatorio/secoes/`. As instruções de compilação estão em `relatorio/README.md`. Coloque os gráficos em `figuras/`. O relatório em PDF deve apresentar a resolução detalhada das questões 1 a 6, os resultados e sua discussão; a questão bônus é opcional. A entrega também deve incluir o código e o ambiente reproduzível. Consulte o enunciado para os requisitos completos e as regras de autoria.

## Convenções de colaboração

Escreva documentação, comentários, nomes descritivos, mensagens de commit e nomes de branches em português brasileiro. Preserve nomes exigidos por ferramentas, bibliotecas e pelo enunciado.

Para branches, use palavras minúsculas, sem acentos, separadas por hífens, com um prefixo que indique o tipo de trabalho, por exemplo `questao/1-normas-e-metricas` ou `correcao/gradiente-logistico`. Para commits, use mensagens curtas no imperativo, como `Implemente a validação da questão 1` ou `Corrija o cálculo do gradiente`.
