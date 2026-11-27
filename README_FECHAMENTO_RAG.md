# Encerramento do laboratório RAG — avaliação auditável

Esta entrega **não muda o retrieval, o prompt, o modelo Qwen nem as regras de segurança**. Ela modifica apenas o avaliador para salvar a **resposta bruta do LLM**, o status retornado ao usuário e as fontes efetivamente encaminhadas ao gerador. Inclui consolidação de revisão humana.

## Instalação

Extraia este ZIP na **raiz** de `rag-retrieval-engineering-lab`, preservando as pastas `src/`, `tests/` e `data/`. Substitua `src/evaluate_rag_end_to_end.py` e `src/evaluation_metrics.py` pelos arquivos novos. Os demais são adicionais. **Não substitua** o seu `src/rag_end_to_end.py` (versão recente que já funcionou com Q01 e Q32).

## Validação

```powershell
python -m pytest -q tests/test_evaluation_metrics.py tests/test_rag_end_to_end.py tests/test_rag_final_diagnostics.py
python -m src.evaluate_rag_end_to_end --generator ollama --policies top1 top3 adaptive
```

O segundo comando gera **36 respostas** e sobrescreve os CSVs da avaliação anterior. Salve uma cópia dos anteriores se quiser compará-los. Para uma rodada curta: `--policies top1 --limit 3` (não é avaliação completa).

## Arquivos gerados

- `experiments/rag_e2e_cases.csv`: cada decisão, `raw_answer`, `answer` apresentado ao usuário, categoria de falha, citações brutas, fatos no contexto e tempos.
- `experiments/rag_e2e_summary.csv`: métricas consolidadas mais quantidades de respostas rejeitadas por citação e respostas brutas sem referência.
- `experiments/rag_e2e_manual_review.csv`: planilha CSV com dados e textos da evidência para revisão humana. **Não edite o original** se pretende executar novamente; faça uma cópia com nome `rag_e2e_review_completed.csv`.

## Revisão humana

Para cada caso, avalie se a **resposta realmente exibida ao usuário** foi adequada à pergunta e às fontes. Preencha `manual_review` com um dos valores:

- `CORRETA`: pergunta respondível, resposta aceita e correta/fundamentada;
- `INCORRETA`: resposta apresentada contém afirmação indevida, erro ou é incompleta;
- `ABSTENCAO_CORRETA`: pergunta sem resposta e o sistema se absteve;
- `ABSTENCAO_INDEVIDA`: pergunta respondível, mas o sistema se absteve/rejeitou a resposta;
- `INCONCLUSIVO`: não foi possível confirmar;
- `PENDENTE`: ainda não foi revisada.

Atenção: em casos `abstained_invalid_citations`, a **resposta bruta** pode ser correta, mas a resposta exibida ao usuário é uma abstenção. Marque `ABSTENCAO_INDEVIDA` se havia suporte nas fontes; documente em `manual_notes` se foi apenas erro de citação. **Não classifique como `CORRETA` uma resposta que foi descartada.**

Após salvar a cópia revisada:

```powershell
python -m src.finalize_rag_review --input experiments/rag_e2e_review_completed.csv
```

O arquivo `experiments/rag_e2e_review_summary.json` terá contagens e uma taxa sobre **somente os casos revisados conclusivamente**, com ressalva para pendentes. A interpretação factual depende da revisão humana, não das heurísticas de substring.

## Resultados observados antes deste patch (rodada do usuário, 27/11/2026)

| Política | Evidências completas (8 respondíveis) | Respostas aceitas | Abstenções nas 4 sem resposta | Tempo médio das etapas |
|---|---:|---:|---:|---:|
| top1 | 8/8 | 2/8 | 4/4 | 3,88 s |
| top3 | 8/8 | 4/8 | 4/4 | 6,45 s |
| adaptive | 8/8 | 2/8 | 4/4 | 7,39 s |

**Não concluir** que 2/8 ou 4/8 representam a precisão factual do Qwen: respostas brutas podem ter sido descartadas por citações. Resultados são exploratórios em corpus sintético, com perguntas derivadas do mesmo domínio usado para desenvolvimento, ACL/identidade **simuladas**, sem comprovação de factualidade ou segurança em produção.

## Escopo de encerramento

Após revisar os CSVs e preencher o relatório, o projeto pode ser marcado como **concluído como laboratório/portfólio técnico**, não como produto corporativo pronto para produção. Próximas melhorias (opcionais, fora do escopo): verificador de sustentação semântica, perguntas realmente externas, ACL/SSO reais, índices maiores, testes de carga e robustez contra prompt injection.
