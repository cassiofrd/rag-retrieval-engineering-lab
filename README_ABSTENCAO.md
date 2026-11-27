# Etapa: abstenção por evidência insuficiente

## Objetivo

Verificar se um limiar no score bruto do **Cross-Encoder** ajuda a distinguir perguntas respondíveis de perguntas sem resposta, sem ajustar o limiar no conjunto de teste. **Não é** um verificador de factualidade: um score alto não garante evidência suficiente nem impede alucinações.

## Dependências

Esta etapa acrescenta apenas dois arquivos Python ao repositório já existente. Reutiliza:

- `src.embedding_models_experiment` (`prepare_frozen_chunks`, `eligible_indices`, modelos e prefixos E5)
- `src.semantic_threshold_experiment` (manuais sintéticos, evidências e métricas)
- `data/corpus_v3.json` e `data/evaluation_v3.json`
- `sentence-transformers`, `numpy`, `pytest` das etapas anteriores

O programa não utiliza LLM generativo nem APIs pagas. O modelo pode ser baixado na primeira execução.

## Execução

Na raiz do repositório com `.venv` ativado:

```powershell
python -m pytest -q tests/test_abstention_experiment.py
python -m src.abstention_experiment
```

## Fluxo experimental

1. O MiniLM de referência reconstrói os 36 chunks semânticos do V3. O E5 Small gera embeddings de perguntas e chunks com prefixos `query:` e `passage:`.
2. O sistema aplica o snapshot de versão e a ACL **antes** de recuperar candidatos. Uma negação por ACL não equivale à abstenção por falta de resposta.
3. Para cada pergunta, recupera até dez chunks por similaridade cosseno. Um Cross-Encoder reordena esses candidatos; sua maior pontuação bruta é utilizada como sinal experimental de respondibilidade.
4. Separa perguntas de cada classe por ID em dois grupos determinísticos, *calibration* e *test*. Há 15 respondíveis e 2 não respondíveis em cada grupo. Essa separação não é aleatória nem elimina possíveis semelhanças entre perguntas.
5. Calibra um limiar somente nas 17 perguntas de calibração, maximizando acurácia balanceada (sensibilidade e especificidade com peso igual); em empates, prefere menor quantidade de falsos positivos e depois menor quantidade de falsas abstenções.
6. **Não recalibra no teste.** Informa TP, FP, TN, FN e cobertura das evidências no Top 3 entre as consultas respondíveis aceitas.

### Interpretação dos resultados

- **TP:** existe evidência e o sistema tenta responder.
- **FP:** não existe evidência suficiente no gabarito e o sistema tenta responder (*falso aceite*).
- **TN:** não existe evidência e o sistema se abstém.
- **FN:** existe evidência e o sistema se abstém (*abstenção indevida*).

A avaliação do gabarito é **literal**, e não verifica se a resposta de um LLM seria correta. Até mesmo TP com evidência no contexto pode gerar uma resposta errada. Não há resposta produzida nesta etapa.

## Resultados

- `experiments/abstention_cases.csv`: scores, decisões e falsos positivos/negativos por consulta, separados por calibração/teste.
- `experiments/abstention_thresholds.csv`: todos os limiares candidatos e respectivas métricas **somente na calibração**.

## Limitações essenciais

- Apenas **quatro perguntas sem resposta**, duas por partição: as estimativas de especificidade são extremamente instáveis. Não indicar este limiar para produção ou como controle de segurança.
- Um Cross-Encoder pode atribuir pontuação alta a um texto tematicamente relacionado que **não responde** à pergunta. Scores não representam probabilidades calibradas.
- O corpus é sintético e as ACLs são simulações. Sem autenticação real, banco vetorial remoto ou geração de resposta.
- Selecionar o melhor limiar no conjunto de calibração não significa que generalizará; precisamos de muitas mais perguntas negativas independentes, inclusive difíceis, antes de validar uma arquitetura final.

## Próxima evolução

Combinar a política de abstenção com testes de **suficiência de evidência** e avaliação de resposta gerada (factualidade, citações, negativa apropriada). Em produção, manter autorização e versão em camadas determinísticas fora do LLM.
