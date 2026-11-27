# Otimização do limiar de Semantic Chunking

Pré-requisitos: arquivos já instalados das etapas benchmark_v3, top_k_experiment e semantic_chunking_experiment, além de src/pipeline.py. Nenhum arquivo anterior precisa ser alterado. Extraia este ZIP na raiz do repositório.

```powershell
python -m pytest -q tests/test_semantic_threshold_experiment.py
python -m src.semantic_threshold_experiment
```

O experimento usa os mesmos 8 manuais sintéticos por snapshot, 34 perguntas (30 respondíveis), grupos de acesso simulados, modelo de embeddings e Cross-Encoder da etapa anterior. Mantém limite de 260 caracteres, busca vetorial, pool de até 10 e top 3 final. Compara recursive_50, recursive_0 e seis limiares semânticos (0,15 a 0,65, passo 0,10), todos sem overlap. Avalia com e sem reranking. Para cada limiar calcula novamente embeddings das unidades para medir o tempo da estratégia isolada; seria possível reutilizar esses vetores em um sweep otimizado, mas isso alteraria a interpretação de split_ms.

Corta antes da próxima unidade se cosseno < limiar ou se o limite de tamanho seria ultrapassado. semantic_cuts e size_cuts contam condições disparadas; um corte com as duas condições aparece em ambas. Para os baselines recursivos esses campos são zero porque não se instrumentam seus cortes. Não significam ausência de cortes no recursivo.

Saídas em experiments/ (não sobrescrevem os CSVs da etapa anterior): threshold_index.csv, threshold_metrics.csv, threshold_rankings.csv, threshold_boundaries.csv, threshold_chunks.csv.

Representable informa se todas as evidências literais são representáveis nos chunks autorizados, antes da busca; Candidate All Evidence mede a cobertura completa no pool. AllEvidence@3 mede cobertura completa no top 3, Tokens@3 mede tokens do encoder e stage_ms mede tempo parcial (não inclui carga, filtros, E/S, geração). Perguntas sem resposta ficam nos CSVs, não entram nas médias de retrieval. Não há geração nem abstenção.

Compare primeiro representabilidade e cobertura, depois tokens,quantidade de chunks e latência. O corpus é sintético e o mesmo conjunto é usado para escolher hiperparâmetros: resultados exploratórios, não um teste independente. Diferenças de tempos podem depender de hardware e ruído. ACL é uma simulação. Os testes usam embeddings artificiais; a inferência completa requer os modelos locais já baixados.
