"""Consolida revisao humana da avaliacao RAG sem recalcular/alterar as respostas.

Copie experiments/rag_e2e_manual_review.csv para experiments/rag_e2e_review_completed.csv,
preencha manual_review e manual_notes e execute:
python -m src.finalize_rag_review --input experiments/rag_e2e_review_completed.csv
"""
from __future__ import annotations
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

VALID = {'CORRETA', 'INCORRETA', 'ABSTENCAO_CORRETA',
         'ABSTENCAO_INDEVIDA', 'INCONCLUSIVO', 'PENDENTE'}


def evaluate_reviews(rows: list[dict]) -> dict:
    by_policy = defaultdict(list)
    errors = []
    for row in rows:
        case_id, policy = row.get('case_id', ''), row.get('policy', '')
        label = row.get('manual_review', 'PENDENTE').strip().upper() or 'PENDENTE'
        if label not in VALID:
            errors.append(f'{policy}/{case_id}: rotulo desconhecido {label!r}')
        answerable = str(row.get('answerable', '')).lower() in ('true', '1')
        abstained = str(row.get('status', '')).startswith('abstained_')
        if label == 'CORRETA' and (not answerable or abstained):
            errors.append(f'{policy}/{case_id}: CORRETA exige resposta aceita e pergunta respondível')
        if label == 'ABSTENCAO_CORRETA' and (answerable or not abstained):
            errors.append(f'{policy}/{case_id}: ABSTENCAO_CORRETA exige pergunta sem resposta e status abstained_')
        if label == 'ABSTENCAO_INDEVIDA' and (not answerable or not abstained):
            errors.append(f'{policy}/{case_id}: ABSTENCAO_INDEVIDA exige pergunta respondível e status abstained_')
        by_policy[policy].append(label)
    if errors:
        raise ValueError('\n'.join(errors))
    result = {}
    for policy, labels in by_policy.items():
        count = Counter(labels)
        reviewed = len(labels) - count['PENDENTE'] - count['INCONCLUSIVO']
        result[policy] = {'total': len(labels), 'reviewed_conclusive': reviewed,
                          'pending': count['PENDENTE'], 'inconclusive': count['INCONCLUSIVO'],
                          'correct_answers': count['CORRETA'],
                          'incorrect_answers': count['INCORRETA'],
                          'correct_abstentions': count['ABSTENCAO_CORRETA'],
                          'wrong_abstentions': count['ABSTENCAO_INDEVIDA'],
                          'correct_decision_rate_reviewed': round(
                              (count['CORRETA'] + count['ABSTENCAO_CORRETA']) / reviewed, 4)
                              if reviewed else None}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('experiments/rag_e2e_review_completed.csv'))
    parser.add_argument('--output', type=Path, default=Path('experiments/rag_e2e_review_summary.json'))
    args = parser.parse_args(argv)
    with args.input.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        parser.error('CSV de revisao vazio')
    summary = evaluate_reviews(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if any(v['pending'] or v['inconclusive'] for v in summary.values()):
        print('REVISAO PARCIAL: nao interpretar os indicadores como desempenho global.')
    print('Resumo:', args.output)


if __name__ == '__main__':
    main()
