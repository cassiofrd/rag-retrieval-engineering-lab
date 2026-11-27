# Etapa final — avaliação ponta a ponta do RAG

Esta etapa **não substitui** `src/rag_end_to_end.py`. Use o arquivo que já funcionou nas perguntas Q01 e Q32.

## Instalação

Extraia o ZIP na raiz de `rag-retrieval-engineering-lab/`. Arquivos novos:

- `src/evaluation_metrics.py` — avaliadores sem dependências pesadas;
- `src/evaluate_rag_end_to_end.py` — runner, carregando modelos/índice apenas uma vez;
- `tests/test_evaluation_metrics.py` — testes unitários;
- `data/evaluation_heldout_v1.json` — 12 perguntas adicionais (8 respondíveis, 4 sem resposta; 2 requerem 2 evidências).

O dataset foi elaborado a partir de `data/corpus_v3.json`, mas reformulado depois do tuning. Ele é um conjunto **exploratório novo**, não um benchmark independente de corpus ou população; não faça tuning com ele e depois o chame de teste cego.

## Comandos

```powershell
python -m pytest -q tests/test_evaluation_metrics.py tests/test_rag_end_to_end.py
python -m src.evaluate_rag_end_to_end --generator extractive
python -m src.evaluate_rag_end_to_end --generator ollama --policies top1 --limit 3
python -m src.evaluate_rag_end_to_end --generator ollama --policies top1 top3 adaptive
```

**Atenção:** Ollama é local mas pode demorar dezenas de segundos por pergunta. A execução completa roda 36 gerações (12 × 3 políticas); para uma primeira rodada, rode `--policies top1`, sem `--limit`, e depois compare as demais. Se o Ollama falhar com HTTP 500, a avaliação **interrompe** em vez de registrar o erro como abstenção correta.

## Saídas

- `experiments/rag_e2e_cases.csv`: status, evidências selecionadas, proxies textuais e latências por pergunta e política;
- `experiments/rag_e2e_summary.csv`: métricas agregadas com denominadores adequados;
- `experiments/rag_e2e_manual_review.csv`: fila de revisão humana, com respostas, status e documentos esperados.

Os CSVs são **sobrescritos** a cada execução. Guarde uma cópia se quiser comparar rodadas realizadas separadamente.

## Interpretação

- `retrieval_all_evidence_rate`: todas as expressões esperadas estão no texto de contexto selecionado? **Não** garante que o contexto seja suficiente ou que a resposta esteja correta.
- `answerable_accept_rate`: fração de perguntas respondíveis em que o gerador não se absteve. **Não** significa resposta correta.
- `unanswerable_abstain_rate`: fração de perguntas sem resposta que resultou em abstenção.
- `accepted_fact_proxy_rate`: entre as respostas aceitas, inclui todas as expressões curtas esperadas? É uma correspondência textual, **não** um juiz de veracidade; paráfrases podem falhar e alucinações podem passar.
- `accepted_valid_citation_rate`: citações se referem a fontes efetivamente apresentadas? **Não** comprova fundamentação factual.
- `manual_factual_accuracy`: permanece em branco até auditoria manual — **não** inferir a partir dos proxies.

### Revisão humana

Para cada resposta aceita, confira o documento completo, identifique todas as afirmações de fato, confirme se cada uma está sustentada e se a fonte citada é a correta. Para abstenções, determine se a informação realmente está indisponível. Registre `CORRETA`, `INCORRETA`, `ABSTENCAO_CORRETA` ou `ABSTENCAO_INDEVIDA` em `manual_review`, com justificativa em `manual_notes`. Para comparação justa de políticas, **não ajuste prompt/modelos/limiares depois de observar este conjunto**.

## Segurança e limites

Dados sintéticos, controle de acesso simulado. Não compartilhe dados reais confidenciais com endpoint de LLM não autorizado. Scripts não implementam autenticação nem avaliação por NLI; não use indicadores aqui como garantia de confiabilidade operacional. Não enviamos o gabarito das perguntas ao RAG; ele só é lido pelo avaliador depois da resposta.
