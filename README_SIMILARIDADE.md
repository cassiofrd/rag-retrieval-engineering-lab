# Laboratório: normalização e métricas de similaridade

## Objetivo

Comparar diferentes métricas **sem trocar os embeddings**. Assim distinguimos os efeitos da normalização e da função de pontuação dos efeitos de trocar o modelo de embeddings.

## Dependências

Usa `numpy`, `sentence-transformers` e `pytest`, além dos arquivos anteriores do laboratório:

- `src/semantic_threshold_experiment.py`
- `src/embedding_models_experiment.py`
- `data/corpus_v3.json`
- `data/evaluation_v3.json`

Nenhum arquivo anterior precisa ser substituído.

## Execução

Na raiz do repositório, com `.venv` ativado:

```powershell
python -m pytest -q tests/test_embedding_similarity_experiment.py
python -m src.embedding_similarity_experiment
```

O script prepara os mesmos 36 chunks semânticos (limiar 0,15) usados no comparativo anterior, com o MiniLM como encoder de **chunking**. Depois gera embeddings **não normalizados** dos 36 chunks e das consultas usando `intfloat/multilingual-e5-small`. Aplica `passage:` e `query:` corretamente.

Com esses mesmos vetores, compara cinco formas de produzir scores. Em todas, **maior é melhor**:

- `normalized_dot`: produto escalar após normalização L2;
- `cosine_raw`: similaridade cosseno calculada explicitamente a partir de vetores originais (equivalente à anterior);
- `negative_l2_unit`: negativo da distância euclidiana após normalização;
- `raw_dot`: produto escalar original, sem normalização;
- `negative_l2_raw`: negativo da distância euclidiana original, sem normalização.

## Relações matemáticas

Para vetores unitários `u` e `v`:

- `cos(u, v) = u · v`;
- `||u-v||² = 2 - 2 cos(u, v)`.

Logo, produto escalar, cosseno e distância euclidiana em vetores **unitários** produzem o mesmo ranking, exceto possíveis empates numéricos. Os scores não têm a mesma escala.

Com vetores **não normalizados**, a norma (magnitude) dos embeddings afeta o produto escalar e a distância euclidiana. Rankings podem mudar. Isso não garante melhora ou piora: depende da distribuição dos vetores e do modelo.

**Atenção:** `multilingual-e5-small` é normalmente usado com embeddings normalizados e similaridade cosseno. As duas métricas cruas são testes deliberadamente exploratórios, não uma configuração recomendada sem validação.

## Saídas

- `experiments/similarity_index.csv` — dimensões, normas e tempo de geração dos embeddings;
- `experiments/similarity_metrics.csv` — métricas por pergunta e método (inclusive perguntas sem resposta, mas excluídas das médias);
- `experiments/similarity_rankings.csv` — top 10 com scores, norma e texto de cada chunk.

### O que inspecionar

1. `normalized_dot` e `cosine_raw` devem coincidir numericamente, dentro de erro de ponto flutuante.
2. `negative_l2_unit` deve preservar o mesmo ranking do cosseno (até empates).
3. `raw_dot` e `negative_l2_raw` podem mover candidatos para posições diferentes.
4. Veja `top1_changed` para medir quantas perguntas mudaram de primeiro candidato, **incluindo** as quatro sem resposta; os Hit@K são calculados apenas nas 30 perguntas respondíveis.

## Limitações

- Corpus e ACL são **simulados**; não mede segurança de produção.
- Não inclui reranking nem geração com LLM, para isolar o efeito da métrica.
- Tempos parciais locais, não incluem download e inicialização.
- Este experimento não faz redução de dimensionalidade. A dimensionalidade fica fixa em 384; isso será uma etapa separada.
- Scores entre métodos não devem ser comparados em valor absoluto.
