# Semantic chunking — laboratório local

Requer as etapas Benchmark V3 e Top K já instaladas, além de `src/pipeline.py` e das dependências anteriores. Não substitui arquivos existentes.

```powershell
python -m pytest -q tests/test_semantic_chunking_experiment.py
python -m src.semantic_chunking_experiment
```

## Delineamento

O V3 contém textos muito curtos. Para testar fronteiras internas, o programa monta manuais sintéticos por departamento, ano de consulta e conjunto idêntico de grupos, a partir de documentos vigentes e autorizados para o perfil fictício `benchmark_readers`. A seleção da versão precede a ACL. Os snapshots são mantidos separados: não se misturam anos nem ACLs. É uma transformação experimental, não uma recomendação de consolidar documentos reais em produção. As perguntas são as mesmas; a evidência é remapeada para o manual de origem e, quando a frase é ambígua, ampliada para a frase original que a contém. Não compare os valores diretamente com o Benchmark V3: mudou a unidade documental.

Quatro estratégias: recursivo 260/50, recursivo 260/0, semântico 260/0 com limiar de cosseno 0,45 ou 0,65. O semântico calcula embeddings normalizados de frases, calcula o produto escalar entre vizinhas e corta quando a similaridade é inferior ao limiar ou a adição da próxima frase ultrapassa 260 caracteres. Não usa LLM generativo. Frases longas são subdivididas antes. Limiar maior tende a gerar mais cortes. São valores exploratórios, não defaults universais. O controle sem overlap permite separar parcialmente o efeito de overlap do efeito dos cortes semânticos.

A recuperação é vetorial com e sem Cross-Encoder; o reranker recebe até 10 candidatos e o top 3 é usado para as métricas principais. Os modelos são os mesmos das etapas anteriores. As 30 perguntas respondíveis entram nas médias, mesmo quando nenhuma unidade preserva uma evidência inteira. `representable` mede essa cobertura estrutural (gabarito literal). `candidate_all_evidence` mede a cobertura completa nos dez candidatos. Os quatro casos sem resposta são registrados nos CSVs sem métricas de acerto, e não existe decisão de abstenção.

## Saídas

- `experiments/semantic_index.csv`: tamanho dos chunks, tokens, possível truncamento (limite do encoder), tempo de divisão e de embeddings finais. A divisão semântica inclui a inferência de frases.
- `experiments/semantic_metrics.csv`: métricas por método, estratégia e pergunta.
- `experiments/semantic_rankings.csv`: rankings, textos e scores.
- `experiments/semantic_boundaries.csv`: pares vizinhos, similaridades e motivo de cada corte.
- `experiments/semantic_chunks.csv`: chunks e tamanhos.

Tokens são contados com o tokenizer do bi-encoder, não do LLM gerador. Tempos parciais, sem carregamento, E/S, filtros e geração; embedding da consulta compartilhado entre estratégias. O corpus é sintético, não há conjunto independente, autenticação, resposta generativa nem abstenção. Os testes unitários passaram no ambiente de preparação; inferência real deve ser executada localmente.
