# Laboratório RAG — Matryoshka Representation Learning

## Objetivo

Comparar prefixos 1024, 512, 256, 128, 64 e 32 de **um mesmo modelo Matryoshka**; gerar embeddings completos UMA VEZ e reduzir para cada dimensão, normalizando novamente após truncar. Comparar opcionalmente com E5 Small 384D (baseline externo).

**Modelo:** `sentence-transformers/static-similarity-mrl-multilingual-v1` — Apache 2.0, multilíngue, 1024D, treinado com Matryoshka loss. Seu próprio cartão diz que **não é destinado a retrieval**, e sim a tarefas de similaridade textual. Este é um experimento de compressão, NÃO uma indicação de substituí-lo pelo E5 em produção. Referência: https://huggingface.co/sentence-transformers/static-similarity-mrl-multilingual-v1

## Metodologia

- Corpus V3 de 38 documentos → oito manuais por snapshot.
- MiniLM gera os limites dos chunks semânticos (threshold 0,15) uma única vez; mantidos congelados.
- O modelo Matryoshka gera embeddings completos para os mesmos chunks e 34 perguntas apenas uma vez; para cada dimensão, fazemos slice `[:, :dim]` **e renormalizamos**. Não há PCA nem ajuste supervisionado.
- Em todos os cenários: cosseno (produto escalar de vetores unitários), Top 10, métricas somente das 30 perguntas respondíveis; as quatro sem resposta entram nos CSVs. O benchmark conserva os filtros de ano e grupos simulados do experimento.
- E5 recebe prefixos `query: ` e `passage: `.
- Sem Cross-Encoder, para isolar o impacto dos embeddings.
- Os prefixos do Matryoshka são comparáveis **entre dimensões do mesmo modelo**; E5 tem espaço vetorial diferente.
- Tempos são batch local, não tempo total de consulta, e ao reduzir dimensão NÃO se economiza a inferência do encoder neste método: os 1024 valores são calculados e depois truncados.

## Instalação e execução

Copie os arquivos sem substituir nenhum outro. Requer módulos anteriores `src.semantic_threshold_experiment`, `src.embedding_models_experiment`, arquivos `data/corpus_v3.json`, `data/evaluation_v3.json` e suas dependências existentes.

```powershell
python -m pytest -q tests/test_matryoshka_experiment.py
python -m src.matryoshka_experiment
```

Para omitir E5 e avaliar somente Matryoshka:

```powershell
python -m src.matryoshka_experiment --skip-e5
```

Primeira execução: download de modelo novo, sujeito a cache e conexão Hugging Face.

## Saídas

- `experiments/matryoshka_index.csv`: dimensões, armazenamento vetorial bruto, qualidade média e tempos batch de codificação.
- `experiments/matryoshka_metrics.csv`: métricas por pergunta e configuração.
- `experiments/matryoshka_rankings.csv`: rankings detalhados.

Os dados são sintéticos e o corpus é pequeno. Não usamos conjunto de teste independente: não interprete o melhor valor como desempenho comprovado em produção.

## Próximos passos

Query rewriting/multi-query, abstenção e avaliação independente, indexação com mecanismo vetorial real, geração de respostas e integração com agentes.
