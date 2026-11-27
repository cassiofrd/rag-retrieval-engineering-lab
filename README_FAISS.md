# Etapa FAISS — busca vetorial persistente e escopo de autorização

**Objetivo**: comparar um `IndexFlatIP` (busca exata por produto interno com vetores unitários) com o NumPy e demonstrar como persistir e recuperar um índice vetorial sem alterar os cortes e as perguntas do Benchmark V3.

## Instalação (Windows / .venv)

```powershell
python -m pip install faiss-cpu
python -m pytest -q tests/test_faiss_index_experiment.py
python -m src.faiss_index_experiment --rebuild
```

Na segunda execução, pode omitir `--rebuild` para carregar o índice em disco:

```powershell
python -m src.faiss_index_experiment
```

Requer arquivos existentes do laboratório: `src.embedding_models_experiment`, `src.semantic_threshold_experiment` e módulos importados por eles; `data/corpus_v3.json` e `data/evaluation_v3.json`. Não substitui arquivos anteriores. Não necessita Azure nem API paga.

## O que faz

1. Materializa os mesmos **8 manuais** por ano/snapshot e produz os **36 chunks** com `semantic_015` usando o MiniLM, exatamente como nos experimentos de embeddings.
2. Usa `intfloat/multilingual-e5-small` para calcular embeddings de documentos com prefixo **`passage: `** e consultas com **`query: `**.
3. Normaliza embeddings, persiste arquivos em `experiments/faiss_e5_semantic015/`: `global.faiss`, `vectors.npy`, `manifest.json`. O manifesto contém IDs estáveis dos chunks, hash do texto, escopo, modelo e hash dos vetores; impede reúso acidental quando o corpus/ACL muda.
4. **Antes da busca**, seleciona somente chunks cujo snapshot/ACL são permitidos, construindo um `IndexFlatIP` exato sobre o subconjunto. Assim a busca não faz top-k global seguido de filtro, que poderia ocultar resultados elegíveis. Neste laboratório os grupos são **simulados**: um produto real precisa autenticar o usuário e obter grupos de fonte confiável.
5. Compara ranking local exato com NumPy em todas as 34 perguntas, calcula métricas nas 30 respondíveis e grava `experiments/faiss_comparison.csv` e `experiments/faiss_rankings.csv`.

## Expectativas

- O `IndexFlatIP` não é ANN: é um índice **exato**. Com entradas idênticas, FAISS e NumPy devem produzir rankings equivalentes, exceto possíveis desempates ou pequenas diferenças numéricas em float32.
- **Não esperamos melhora em Hit@1, MRR ou AllEvidence** por substituir NumPy por FAISS exato.
- Os tempos de `faiss` incluem a construção do subíndice por pergunta; portanto, não é benchmark confiável de throughput/latência de produção. Com 36 chunks, NumPy poderá ser mais rápido.
- A persistência do índice **não persiste autenticação**, não é um banco de dados transacional e não substitui avaliação de geração. `global.faiss` é um arquivo de demonstração; resultados da aplicação nunca devem consultar esse índice global sem política de autorização.
- Arquivos locais do índice devem vir de origem confiável; o manifesto não é mecanismo criptográfico de segurança contra atacante que possa reescrevê-lo.
- Se editar corpus, estratégia de chunking, modelos ou ACL, recrie o índice com `--rebuild`.

## Próxima etapa

Integrar o retriever de índice local ao pipeline de perguntas e respostas com referências, validação de evidência e observabilidade.
