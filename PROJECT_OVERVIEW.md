# RAG Retrieval Engineering Lab — conclusão técnica

## Objetivo

Laboratório reprodutível de engenharia de recuperação aumentada por geração (RAG), utilizando documentos corporativos **sintéticos**, executado localmente.

## Pipeline final demonstrativo

1. Fonte documental e snapshot/versionamento em corpus V3.
2. Chunking semântico (`semantic_015`), com seleção e expansão Parent-Child.
3. Embeddings `intfloat/multilingual-e5-small`, normalizados (384 dimensões).
4. Índice FAISS `IndexFlatIP` com persistência em disco e comparação de resultados com NumPy.
5. Controle de acesso **simulado** aplicado à seleção dos candidatos.
6. Reranking com `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`.
7. Política de contexto `top1`/`top3`/`adaptive`.
8. Geração local opcional com Ollama `qwen2.5:3b`.
9. Resposta com fontes, abstenção e métricas de tempo por etapa.
10. Avaliação com recuperação, diagnóstico de citações e revisão humana.

## O que foi estudado

Chunking, sobreposição e hashing de chunks; metadados e sincronização; busca vetorial e BM25; fusão RRF; controle de acesso simulado e versionamento; Cross-Encoder; Top K; chunking semântico; Parent-Child; comparação de encoders; normalização e métricas geométricas; PCA; embeddings Matryoshka; query rewriting/multi-query; limiares de abstenção; persistência FAISS; RAG ponta a ponta e avaliação.

## Comandos de demonstração

```powershell
python -m pytest -q
python -m src.rag_end_to_end --demo-question Q01 --generator ollama
python -m src.rag_end_to_end --demo-question Q32 --generator ollama
python -m src.evaluate_rag_end_to_end --generator extractive
python -m src.evaluate_rag_end_to_end --generator ollama --policies top1 top3 adaptive
```

Os resultados da avaliação aparecem em `experiments/`. Faça revisão manual das respostas e execute `src.finalize_rag_review` conforme `README_FECHAMENTO_RAG.md`.

## Evidências de funcionamento (observações anteriores do laboratório)

- FAISS e NumPy retornaram Top 10 idêntico em 34 perguntas do benchmark V3.
- Q01 teve resposta correta sobre 30 dias com autocitação por correspondência textual exata.
- Q32 apresentou abstenção correta no teste local.
- No lote de 12 perguntas adicionais, as oito respondíveis apresentaram cobertura textual completa das evidências, mas a aceitação do gerador variou entre 2/8 (`top1`) e 4/8 (`top3`); as quatro sem resposta foram rejeitadas nas três políticas.

**Limitação decisiva:** essas observações não comprovam acurácia factual geral. Os conjuntos são sintéticos, pequenos e não externos. A associação textual de citações e o proxy de substring não substituem revisão de afirmações. Não é um sistema de produção nem há autenticação ou ACL corporativa real.

## Critério de encerramento

Este projeto pode ser considerado **finalizado como laboratório de portfólio** quando (a) a suíte de testes passar, (b) as 12 perguntas forem avaliadas, (c) as respostas e abstenções forem revisadas e os resultados registrados, (d) o README e as limitações forem publicados. Melhorias futuras ficam fora do escopo desta versão.
