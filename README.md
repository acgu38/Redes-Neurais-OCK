# Redes Neurais OKC

Este repositório contém um pipeline para coletar dados da NBA utilizando como base os dados do time Oklahoma City Thunder, preparar features e treinar modelos preditivos utilizando regressão linear e logística. Também inclui uma interface web para selecionar variáveis (X e Y), treinar o modelo e visualizar resultados.

Como usar:

- Construir imagem Docker:

```bash
docker build -t my-python-app .
```

- Rodar com Docker:

```bash
docker run -p 5000:5000 my-python-app
```

- Ou usando docker-compose:

```bash
docker compose up --build
```

- Rodar testes localmente (com virtualenv/venv ativado):

```bash
pip install -r requirements.txt
pytest
```

Uso rápido (pré-requisitos): instale dependências do projeto:

```powershell
& 'C:\Users\arthu\Documents\Pessoal\Estudos\Redes Neurais\.venv\Scripts\python.exe' -m pip install -r 'C:\Users\arthu\Documents\Pessoal\Estudos\Redes Neurais\requirements.txt'
```

Coletar dados OKC e rodar regressão linear:

```powershell
& 'C:\Users\arthu\Documents\Pessoal\Estudos\Redes Neurais\.venv\Scripts\python.exe' -m src.run_analysis --model linear --x "PTS,AST,REB" --y "PTS" --season "2024-25" --team OKC
```

Rodar regressão logística (exemplo: prever vitória/derrota — Y deve existir como 0/1 na base):

```powershell
& 'C:\Users\arthu\Documents\Pessoal\Estudos\Redes Neurais\.venv\Scripts\python.exe' -m src.run_analysis --model logistic --x "OFF_RATING,DEF_RATING,HOME" --y "WIN" --season "2024-25" --team OKC
```

Notas importantes:
- O coletor usa `nba_api` e aplica headers personalizados (User-Agent, Referer, Origin) de forma "best effort" para mimetizar um navegador.
- Há um delay padrão entre chamadas para evitar rate-limiting (2s por chamada). Que pode ser ajustado com `--delay`.


## Tutorial simples de como rodar com Docker

1) Build e start com docker-compose:

CMD
```cmd
docker compose up --build -d
```

2) Abra o frontend no seu navegador:

http://localhost:5001/

3) Como usar a interface web
- A página lista as colunas numéricas disponíveis do arquivo processado mais recente em `data/processed`.
- Selecione as variáveis independentes (X) (Ctrl/Cmd+click para múltiplas) e escolha Y.
- Submeta o formulário. O servidor executará o treino e exibirá o resultado.


