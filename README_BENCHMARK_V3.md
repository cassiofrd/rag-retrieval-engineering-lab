# Benchmark v3 — retrieval e reranking

Extraia na raiz do projeto existente. Não substitui arquivos anteriores; utiliza `src.pipeline` e a função `tokenize` de `src.hybrid_retrieval_experiment`.

```powershell
python -m pytest -q tests/test_benchmark_v3.py
python -m src.benchmark_v3
```

38 documentos sintéticos, 34 perguntas (30 respondíveis e quatro sem evidência). Mesmo bi-encoder e cross-encoder das etapas anteriores; chunking recursivo de 260 caracteres, overlap 50. Comparação: vetorial, BM25, RRF (k=60, até 20 por método), RRF + Cross-Encoder (top 10). O RRF recebe candidatos BM25 com correspondência lexical, inclusive se o score for negativo, em vez de exigir score positivo como no experimento v2. Todos os quatro métodos compartilham o mesmo conjunto elegível por consulta.

As datas de referência são fornecidas explicitamente pela avaliação, sem interpretação automática da intenção. Seleciona a última versão de cada família até o ano informado e aplica ACL fictícia antes da busca. Todos os documentos são destinados ao grupo benchmark_readers; sem filtro de departamento, para preservar concorrência entre temas. Não representa segurança de produção. Historicamente há menos documentos disponíveis em 2024, por construção.

O gabarito literal identifica spans de evidência pela origem e pelo texto para fins de avaliação; não determina os rankings. As perguntas sem resposta têm métricas em branco e aparecem em diagnóstico separado. Não há limiar de abstenção ou geração de resposta. MRR@10 é truncado em dez. AllEvidence@10 ajuda a verificar o teto do reranking híbrido. Os tempos parciais incluem construção do BM25 por consulta, excluem filtros, I/O, carga dos modelos e geração; não representam latência de serviço em produção.

Resultados: `experiments/benchmark_v3_metrics.csv` e `experiments/benchmark_v3_rankings.csv`. O benchmark é sintético, exploratório, sem conjunto de teste independente; não comparar diretamente métricas agregadas com v2 como se fossem as mesmas perguntas. Os testes verificam corpus, evidências, ACL/versões, métricas e fusão. Inferência completa deve ser executada no ambiente local com modelos já baixados.
