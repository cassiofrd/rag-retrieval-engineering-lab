# Parent-Child Retrieval

Execute na raiz do projeto, após as etapas Benchmark V3, Top K, Semantic Chunking e Semantic Thresholds:

```powershell
python -m pytest -q tests/test_parent_child_experiment.py
python -m src.parent_child_experiment
```

Não substitui arquivos anteriores nem requer dependências novas. Usa os mesmos manuais, perguntas, modelos, K=10 e top 3. Compara recursive_50, semantic_015 e duas expansões dos mesmos filhos de semantic_015 (pais de até 400 ou 600 caracteres). Os pais são construídos agrupando filhos contíguos sem overlap, dentro do mesmo manual/snapshot/ACL. Apenas filhos têm embeddings. Os pais são textos armazenados; em produção poderiam estar em um document store. Após reranking, expandimos os mesmos três filhos, removemos pais duplicados, verificamos novamente a autorização e não fazemos backfill. Assim a comparação isola expansão, não mudança do ranking. A latência das variantes compartilha a medição da busca/reranking dos mesmos filhos; expansion_ms mede apenas a expansão local em memória. Não simula acesso remoto.

`candidate_child_all_evidence` e `child_all_evidence` medem recuperação nos filhos; `context_all_evidence` mede cobertura nos textos finais (até 3), não qualidade de respostas geradas. Contextos com mais texto podem aumentar cobertura e também ruído. Os tokens são do encoder, não do LLM. Não há limite global de tokens, geração, autenticação real nem teste independente. As quatro perguntas sem resposta estão nos CSVs, não nas médias de qualidade. As métricas usam evidência literal do benchmark, não julgamento semântico. O corpus sintético usa snapshots separados; em produção não agrupe documentos com permissões ou vigências incompatíveis, e mantenha a autorização sincronizada com a fonte confiável. As verificações locais não constituem uma fronteira de segurança de produção.

Saídas: `experiments/parent_child_index.csv`, `parent_child_metrics.csv`, `parent_child_contexts.csv`, `parent_child_parents.csv`. Compare cobertura final, tokens e quantidade de contextos únicos; não compare tempos absolutos entre execuções sem controlar o ambiente.
