# Top K — Benchmark V3

Extraia na raiz do projeto após instalar a etapa Benchmark V3. Nenhum arquivo existente deve ser substituído. Execute `python -m pytest -q tests/test_top_k_experiment.py` e `python -m src.top_k_experiment`.

Mantém corpus V3, modelos, chunking 260/50, política de versões, ACL simulada e RRF (k=60, listas de origem limitadas a 20). Compara vector e hybrid_rrf com pools de 5, 10 e 20; Top 3 final fixo. Se houver menos candidatos, usa todos os disponíveis. O Cross-Encoder é executado separadamente por configuração, não reutiliza scores para medir tempo. A busca inicial é compartilhada por pergunta e seu tempo é atribuído a cada configuração; não representa seis requisições independentes. Um warm-up inicial e rotação da ordem reduzem, mas não eliminam, viés temporal. Latência exclui carregamento, filtros, E/S e geração; uma medição por pergunta/configuração, sem percentis.

- `candidate_all_evidence`: todas as evidências presentes no pool antes de reranking; teto de AllEvidence@3.
- `actual_k`: quantidade efetiva de candidatos.
- `before_*`: métricas da busca original no Top 3; `Hit@1`, `Hit@3`, `AllEvidence@3`, `EvidenceCoverage@3`: métricas após reranking.
- CSVs `experiments/top_k_metrics.csv` e `experiments/top_k_rankings.csv` (inclui posições antes/depois e flag selected).
- Perguntas sem resposta: scores diagnósticos, excluídas das métricas; não há decisão de abstenção.

Corpus sintético, sem teste independente ou autenticação real. Não generalizar resultados. Testes unitários usam predições simuladas, não executam os modelos.
