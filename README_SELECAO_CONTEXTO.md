# RAG Lab — seleção de contexto e abstenção (etapa de integração)

## Instalação

Extraia o ZIP **na raiz do repositório** `rag-retrieval-engineering-lab`, aceitando sobrescrever **apenas** `src/rag_end_to_end.py` e `tests/test_rag_end_to_end.py`. O restante do projeto não deve ser substituído. O arquivo `src/rag_end_to_end.py` contém o prompt simplificado que funcionou no teste com F1; a filtragem temporária `if e.ref == 'F1'` foi removida.

## Objetivo

A Q01 funcionou com apenas F1 e falhou com F1+F2. A nova etapa permite controlar o **número de evidências enviadas ao Ollama** usando a classificação do Cross-Encoder, **não uma referência fixa**.

Políticas disponíveis:

- `top1` (padrão): somente o filho melhor classificado, expandido para o documento-pai autorizado. O cenário de Q01 tende a ter menos ruído, mas essa política pode omitir evidências para perguntas com várias partes.
- `top3`: até 3 filhos melhor classificados, com expansão/deduplicação de pais. Pode elevar cobertura, mas traz ruído.
- `adaptive`: seleciona filhos cujos **logits brutos** do Cross-Encoder estejam a no máximo `score-gap` do melhor, limitados a 3. O valor padrão de `0.75` é apenas um parâmetro para estudo, **não calibrado**, não é probabilidade nem limiar de suficiência.

As referências `[F1]`, `[F2]` são atribuídas somente **depois** da seleção e expansão; o gerador recebe exatamente as evidências listadas na saída. ACL e snapshot seguem verificados antes da busca e novamente na expansão.

O gerador reconhece certas paráfrases de abstenção e passa a classificá-las como `abstained_model`, inclusive quando o LLM inclui uma referência indevida. A detecção é heurística; pode não abranger todas as redações. `generated_unverified` continua **sem validação factual**.

## Execução no Windows/PowerShell

```powershell
python -m pytest -q tests/test_rag_end_to_end.py
python -m src.rag_end_to_end --demo-question Q01 --generator ollama
python -m src.rag_end_to_end --demo-question Q32 --generator ollama
python -m src.rag_end_to_end --demo-question Q01 --generator ollama --context-policy top3
python -m src.rag_end_to_end --demo-question Q01 --generator ollama --context-policy adaptive --score-gap 0.75
```

Os 12 testes unitários foram executados no ambiente de desenvolvimento; a geração com Ollama deve ser testada na sua máquina. O Qwen 2.5 3B ainda pode errar a resposta mesmo quando recebe a fonte correta.

## Limitações e continuidade

1. `top1` é um **baseline para reduzir ruído**, não uma solução para perguntas que exigem vários documentos. Avalie `top3` e `adaptive` com consultas multi-evidência, sem assumir que irão melhorar.
2. O Cross-Encoder mede relevância, **não suficiência**. Não usar gap de logits para garantir segurança.
3. Citações são validadas apenas por ID, não por conteúdo. Não existe verificador factual nesta etapa.
4. O estudo usa ACL e identidades simuladas; **não deve ser exposto como serviço corporativo**.
5. Ao trocar de política, execute com as mesmas perguntas e compare respostas, abstenções e fontes. A etapa final é realizar avaliação independente do RAG de ponta a ponta com um conjunto de perguntas não usado para ajustar a política.
