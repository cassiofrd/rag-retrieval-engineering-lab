# Etapa: Query Rewriting e Multi-Query Retrieval

## Objetivo

Comparar três estratégias mantendo congelados os 36 chunks semânticos gerados pelo MiniLM (`semantic_015`), os embeddings E5 Small (`query:`/`passage:`) e os mesmos filtros sintéticos de ano e grupo:

1. **original**: consulta do usuário sem modificações;
2. **rewritten_only**: consulta reformulada por glossário, quando houver termo aplicável;
3. **multi_rrf**: recuperação separada da consulta original e da alternativa, combinada por Reciprocal Rank Fusion (RRF, k=60, pool de 10 por variante).

Quando a pergunta não tem reformulação, não há linha `rewritten_only` e o `multi_rrf` equivale ao original. **Não interpretamos o ganho/queda como efeito de um LLM**: esta etapa usa apenas substituições determinísticas de sinônimos. Não utiliza respostas nem anotações de relevância para construir reformulações.

## Instalação

Copie o conteúdo do ZIP na raiz de `rag-retrieval-engineering-lab`, preservando as pastas. A implementação usa os arquivos existentes `src.embedding_models_experiment`, `src.semantic_threshold_experiment`, `src.semantic_chunking_experiment`, `data/corpus_v3.json` e `data/evaluation_v3.json`. Não substitua nenhum arquivo.

Na venv:

```powershell
python -m pytest -q tests/test_query_rewriting_experiment.py
python -m src.query_rewriting_experiment
```

Para uma pergunta específica (1 a 34):

```powershell
python -m src.query_rewriting_experiment --question 1
```

## CSVs

- `experiments/query_rewriting_metrics.csv`: métricas de ranking por pergunta e método;
- `experiments/query_rewriting_rankings.csv`: Top 10 e rótulos de relevância;
- `experiments/query_rewriting_variants.csv`: original e reformulação auditáveis.

## Pontos metodológicos importantes

- Os filtros de acesso e o snapshot são aplicados **antes** de todas as buscas. Uma reformulação não autoriza o acesso a documentos extras.
- A reformulação preserva a pergunta original, evita acrescentar números/anos e não usa a resposta esperada. Ainda assim, **sinônimos podem alterar nuances**, portanto precisam de revisão antes de produção.
- `multi_rrf` combina rankings e pode piorar o resultado. Não assume melhoria automática.
- O número de perguntas sem reformulação reduz a força estatística da comparação `rewritten_only`; essa condição está explícita no CSV.
- Métricas de consulta respondível não avaliam a capacidade de abstenção para as quatro perguntas sem resposta.
- `query_embedding_ms` é o tempo agregado para codificar todas as variantes de uma pergunta, **não** latência separada de cada método. Recomenda-se medir timings end-to-end repetidos antes de decisão de implantação.
- Os resultados ainda usam um corpus sintético e o gabarito que orientou etapas anteriores. Para avaliação independente, precisamos de outro conjunto, não utilizado para ajustar o glossário.
- Próxima etapa: query rewriting por LLM (opcional, com modelo local), mecanismos de abstenção e validação independente.
