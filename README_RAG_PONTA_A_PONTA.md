# Laboratório RAG — primeira integração ponta a ponta

## O que a etapa entrega

- Reaproveita `semantic_015` congelado pelo MiniLM, embeddings E5 Small e o índice FAISS persistido (`experiments/faiss_e5_semantic015`).
- Restringe o conjunto de busca por **snapshot + ACL simulada ANTES de procurar** (subíndice FAISS autorizado).
- Usa Top 10 + Cross-Encoder para selecionar até três filhos e expandi-los em pais de até 600 caracteres, validando a autorização novamente.
- **Modo padrão extractive:** mostra trechos autorizados com identificadores `[F1]`, sem LLM e sem afirmar que respondem à pergunta.
- **Modo opcional ollama:** gera resposta com modelo local e exige pelo menos uma citação no conjunto de fontes. Citações são validadas apenas sintaticamente; um texto com fonte existente ainda pode não sustentar as afirmações.
- Mede latência das fases de retrieval, reranking, expansão e geração, excluindo carga inicial dos modelos.

## Instalação e uso

Na raiz do projeto original, extraia o ZIP sem apagar arquivos existentes.

```powershell
python -m pip install faiss-cpu
python -m pytest -q tests/test_rag_end_to_end.py
python -m src.rag_end_to_end --demo-question Q01
python -m src.rag_end_to_end --demo-question Q32
python -m src.rag_end_to_end --question "Qual é o prazo padrão de entrega?" --as-of 2026
```

Na primeira execução, se ainda não existir índice FAISS válido, ele será criado. Se o corpus mudar, execute novamente com `--rebuild`:

```powershell
python -m src.rag_end_to_end --demo-question Q01 --rebuild
```

### Geração REAL com Ollama (opcional)

Instale Ollama no Windows conforme a documentação oficial: https://ollama.com/download/windows . Em um terminal:

```powershell
ollama pull qwen2.5:3b
```

Com Ollama em execução:

```powershell
python -m src.rag_end_to_end --demo-question Q01 --generator ollama --ollama-model qwen2.5:3b
python -m src.rag_end_to_end --demo-question Q32 --generator ollama --ollama-model qwen2.5:3b
```

`qwen2.5:3b` é apenas uma escolha prática sugerida, não um modelo validado para este corpus. Rodar um LLM local requer RAM/CPU suficientes. O endpoint é restrito a loopback e não há chamadas para Azure.

### Teste estruturado

```powershell
python -m src.rag_end_to_end --demo-question Q01 --json
```

## Limitações fundamentais

1. `benchmark_readers` e o ano informado são **escopos fictícios do laboratório**; não há autenticação nem autorização corporativa real. NÃO exponha o CLI como API pública. As permissões devem vir de backend autenticado em ambiente real.
2. A quantidade de evidências recuperadas **não indica suficiência**. O limiar do Cross-Encoder não foi usado como regra de segurança porque causou muitos falsos negativos.
3. O LLM pode alucinar e até citar documentos que não sustentam sua resposta. Validar IDs de fontes **não** é verificar factualidade. O status `generated_unverified` é proposital.
4. O índice é exato e pequeno; recriamos subíndices autorizados por pergunta. Não é benchmark de escala.
5. Os textos são dados não confiáveis: um prompt pode reduzir, mas não eliminar, riscos de prompt injection.
6. Não usar `evaluation_v3.json` para decidir respostas — ele é usado apenas na preparação do corpus/snapshots preexistentes.
7. `snapshot_manuals` é um utilitário do benchmark, não um parser genérico para arquivos corporativos.

## Próxima e última entrega

Avaliação de ponta a ponta com conjunto **independente** de perguntas, classificação de suficiência de evidências, checagem de apoio factual e documentação de como executar/reproduzir o projeto. Não declarar segurança de produção antes dessas validações.
