# Laboratório — Comparação de modelos de embeddings

Este experimento **não altera** os arquivos antigos. Usa `data/corpus_v3.json` e `data/evaluation_v3.json`.

## Pergunta experimental

Mantendo o chunking, o gabarito, o modelo de reranking, o Top K e a política de acesso **constantes**, qual modelo produz melhor recuperação e a que custo de indexação/armazenamento?

## Modelos

- `baseline`: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dimensões).
- `e5_small`: `intfloat/multilingual-e5-small` (384 dimensões). **Obrigatório** prefixar consultas com `query: ` e documentos com `passage: `; omitir os prefixos prejudica a comparação.
- `distiluse`: `sentence-transformers/distiluse-base-multilingual-cased-v2` (512 dimensões).

Os modelos não compartilham espaço vetorial. **Sempre re-encode TODOS os documentos ao trocar o modelo.** Nunca misture vetores de modelos diferentes no mesmo índice de similaridade.

## Controle experimental

1. Gera uma única vez os 36 chunks `semantic_015` com o MiniLM original. Essa decisão fica **congelada** para os três modelos.
2. Constrói pais com limite de 600 caracteres a partir desses mesmos filhos.
3. Cada modelo indexa os mesmos textos, com os respectivos prefixos e embeddings normalizados.
4. Para cada pergunta: filtros simulados por snapshot e grupo; busca cosseno (top 10); reranking pelo mesmo Cross-Encoder (top 3); opcional expansão de contexto parent600.
5. Avalia as 30 perguntas respondíveis; mantém as quatro perguntas sem resposta apenas para análises posteriores de abstenção.

Assim, a diferença é do **modelo de embeddings e seu protocolo recomendado de entrada**, não da segmentação em chunks. Os prefixes do E5 fazem parte desse protocolo.

## Instalação e execução

Na raiz do projeto, com `.venv` ativado:

```powershell
python -m pytest -q tests/test_embedding_models_experiment.py
python -m src.embedding_models_experiment
```

Para começar com dois modelos e reduzir downloads:

```powershell
python -m src.embedding_models_experiment --models baseline e5_small
```

A primeira execução precisa baixar os novos modelos Hugging Face; nenhuma API paga é necessária. Requer `sentence-transformers`, `numpy` e `pytest`, já usados nas etapas anteriores.

## Arquivos CSV

- `experiments/embedding_models_index.csv`: dimensões, indexação, tamanho bruto dos vetores, contagem de entradas longas.
- `experiments/embedding_models_metrics.csv`: métricas por pergunta para vector e vector_rerank, além da cobertura após expansão parent600.
- `experiments/embedding_models_rankings.csv`: top 10 por pergunta e método com textos e pontuações.

`vector_storage_kb` conta apenas `chunks * dimensões * 4 bytes`; não inclui metadados, índice ANN, replicação ou compressão.

`truncated_documents` detecta textos dos **filhos** cujo comprimento tokenizado ultrapassa `encoder.max_seq_length`; não mede pais, pois o pai não é embeddado.

`stage_ms` é latência parcial; `index_embedding_ms` não inclui carregamento e download do modelo. Benchmarks em CPU são sensíveis a aquecimento e paralelismo. Faça mais de uma rodada para conclusões sólidas.

## Limitações

Corpus sintético pequeno e usado repetidamente em tuning, gabarito literal, permissão simulada, sem calibração de score nem teste independente. A cobertura parent600 não garante correção de respostas geradas. Uma etapa posterior deve usar perguntas reais e conjunto held-out.
