# Inspeção de scores de recuperação

Copie `src/score_inspection_experiment.py` para a pasta `src` do projeto existente. Não precisa alterar `requirements.txt`.

```powershell
python -m src.score_inspection_experiment
python -m src.score_inspection_experiment --profile gestor_corporativo --question 2
python -m src.score_inspection_experiment --profile analista_logistica --question 1
```

A opção `--question` é o número da pergunta em `data/evaluation_v2.json`, começando em 1. Para conferir as perguntas, abra esse arquivo.

O novo programa reaproveita os filtros `eligible_chunks()` que combinam escopo de consulta, ACL e versionamento, **antes** de criar pares para o Cross-Encoder. Sem candidatos autorizados, não chama os modelos. Compara as posições em quatro rankings: cosseno, BM25, RRF e Cross-Encoder. Salva o CSV completo em `experiments/score_inspection.csv`.

O Cross-Encoder neste experimento é avaliado em **todos os candidatos já autorizados** para tornar os scores comparáveis por chunk. Em produção, é mais comum avaliar só os primeiros candidatos de um primeiro estágio, reduzindo latência. O código **não** usa evidências do gabarito para pontuar ou filtrar; usa-as apenas para mostrar rótulo didático `EVIDENCIA`.

Notas: scores não compartilham escala; Cross-Encoder pode emitir logits (não probabilidades); BM25 local simplificado; usuários e permissões são simulados e não constituem segurança de produção. Não enviar arquivos de ACL ou documentos reais a um repositório público.
