"""Calibrate an abstention threshold without using test questions for tuning.

Run: python -m src.abstention_experiment
Requires the existing V3 data and experiment modules. No LLM/API costs.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from time import perf_counter

from src.embedding_models_experiment import MODELS, eligible_indices, prepare_frozen_chunks
from src.semantic_threshold_experiment import ROOT, GROUPS, snapshot_manuals, evidence_sets, metrics

BASELINE = MODELS['baseline']
E5 = MODELS['e5_small']
RERANKER_ID = 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1'
POOL = 10
TOP = 3


@dataclass(frozen=True)
class Case:
    question_id: str
    split: str
    answerable: bool
    score: float
    has_all_evidence: bool
    document_id: str


def split_questions(questions):
    """Stratified deterministic disjoint split; no scores or text used for allocation.

    In this educational benchmark each answerability class is sorted by question ID;
    odd and even positions go to different sets. Do not treat this as independent
    production validation (only two unanswerables in each set).
    """
    classes = {True: [], False: []}
    for q in questions:
        classes[bool(q['evidence'])].append(q)
    if min(map(len, classes.values())) < 2:
        raise ValueError('Need at least 2 answerable AND 2 unanswerable questions')
    result = {}
    for label, entries in classes.items():
        for i, q in enumerate(sorted(entries, key=lambda r: r['id'])):
            if q['id'] in result:
                raise ValueError(f'Duplicate question id: {q["id"]}')
            result[q['id']] = 'calibration' if i % 2 == 0 else 'test'
    return result


def decide(score: float, threshold: float) -> bool:
    """True means attempt to answer. Non-finite scores fail closed."""
    return math.isfinite(score) and score >= threshold


def confusion(cases: list[Case], threshold: float) -> dict:
    """Answerability decision, not factual correctness of generated answers."""
    tp = fp = tn = fn = 0
    for r in cases:
        positive = decide(r.score, threshold)
        if positive and r.answerable:
            tp += 1
        elif positive and not r.answerable:
            fp += 1
        elif not positive and not r.answerable:
            tn += 1
        else:
            fn += 1
    return dict(TP=tp, FP=fp, TN=tn, FN=fn)


def rates(counts: dict) -> dict:
    tp, fp, tn, fn = (counts[k] for k in ('TP', 'FP', 'TN', 'FN'))
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return dict(sensitivity=sensitivity, specificity=specificity,
                balanced_accuracy=(sensitivity + specificity)/2,
                false_answer_rate=fp/(fp+tn) if fp+tn else 0.0,
                abstention_on_answerable=fn/(tp+fn) if tp+fn else 0.0)


def candidate_thresholds(cases: list[Case]) -> list[float]:
    values = sorted({r.score for r in cases if math.isfinite(r.score)})
    if not values:
        raise ValueError('No finite scores')
    mids = [(a+b)/2 for a,b in zip(values, values[1:])]
    # Reject all / accept all are legitimate policy outcomes.
    return [float('-inf'), *mids, float('inf')]


def calibrate(cases: list[Case]):
    """Balance sensitivity and specificity; break ties in favor of fewer FP.

    These choices are exploratory and may not reflect a company's risk tolerance.
    """
    if not cases or not any(r.answerable for r in cases) or not any(not r.answerable for r in cases):
        raise ValueError('Calibration requires both answerability classes')
    rows = []
    for threshold in candidate_thresholds(cases):
        c = confusion(cases, threshold)
        rows.append(dict(threshold=threshold, **c, **rates(c)))
    # Highest balanced accuracy, then lowest false-answer count, then fewest FN.
    best = max(rows, key=lambda r: (r['balanced_accuracy'], -r['FP'], -r['FN']))
    return best, rows


def write_csv(name, rows):
    if not rows:
        raise ValueError('No rows for CSV')
    path = ROOT / 'experiments' / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(path)


def run_inference():
    import numpy as np
    from sentence_transformers import SentenceTransformer, CrossEncoder

    docs = json.loads((ROOT / 'data/corpus_v3.json').read_text(encoding='utf-8'))
    originals = json.loads((ROOT / 'data/evaluation_v3.json').read_text(encoding='utf-8'))
    manuals, questions = snapshot_manuals(docs, originals)
    lookup = {d['document_id']: d for d in manuals}
    splits = split_questions(questions)
    print(f'Corpus V3: {len(docs)} documentos -> {len(manuals)} manuais; {len(questions)} perguntas')
    print('Congelando chunks semantic_015 com MiniLM de referencia...')
    splitter = SentenceTransformer(BASELINE.model_id)
    chunks = prepare_frozen_chunks(manuals, splitter)
    print(f'Chunks congelados: {len(chunks)}')
    del splitter

    print('Carregando E5 Small e Cross-Encoder locais...')
    encoder = SentenceTransformer(E5.model_id)
    reranker = CrossEncoder(RERANKER_ID, max_length=512)
    vectors = np.asarray(encoder.encode([E5.document_prefix + c.text for c in chunks],
                                        normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)
    cases = []
    rows = []
    for q in questions:
        indices = eligible_indices(chunks, lookup, q['as_of'], GROUPS)
        candidates = [chunks[i] for i in indices]
        if not candidates:
            raise ValueError(f'No authorized candidates for {q["id"]}; do not conflate ACL denial with abstention')
        evidence = evidence_sets(candidates, q)
        if any(not group for group in evidence):
            raise ValueError(f'Unrepresented evidence in {q["id"]}; investigate chunking or filters')
        start = perf_counter()
        query_vector = np.asarray(encoder.encode(E5.query_prefix + q['question'],
                                                  normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)
        sims = vectors[indices] @ query_vector
        initial = list(map(int, np.argsort(-sims, kind='stable')))
        pool = initial[:POOL]
        ce = np.asarray(reranker.predict([(q['question'], candidates[i].text) for i in pool],
                                         batch_size=8, show_progress_bar=False), dtype=np.float64).reshape(-1)
        if len(ce) != len(pool) or not np.isfinite(ce).all():
            raise ValueError(f'Invalid Cross-Encoder scores for {q["id"]}')
        ranked = sorted(zip(pool, map(float, ce)), key=lambda p: -p[1])
        top_index, top_score = ranked[0]
        top_indices = [idx for idx, _ in ranked[:TOP]]
        result = metrics(top_indices, evidence)
        complete = bool(result['AllEvidence@3']) if evidence else False
        elapsed = (perf_counter()-start)*1000
        cases.append(Case(q['id'], splits[q['id']], bool(evidence), top_score, complete,
                          candidates[top_index].document_id))
        rows.append(dict(question_id=q['id'], split=splits[q['id']], kind=q['kind'],
                         answerable=bool(evidence), top_ce_score=round(top_score, 6),
                         evidence_all_top3=complete if evidence else '',
                         top_document_id=candidates[top_index].document_id,
                         top_chunk_id=candidates[top_index].id,
                         top_text=candidates[top_index].text,
                         initial_pool=len(pool), elapsed_ms=round(elapsed, 2)))
    return cases, rows


def print_eval(name, cases, threshold):
    c = confusion(cases, threshold)
    r = rates(c)
    accepted = [x for x in cases if decide(x.score, threshold)]
    answerable_accepted = [x for x in accepted if x.answerable]
    with_evidence = sum(x.has_all_evidence for x in answerable_accepted)
    print(f'{name:12} n={len(cases):2} | TP={c["TP"]:2} FP={c["FP"]:2} '
          f'TN={c["TN"]:2} FN={c["FN"]:2} | balanced_acc={r["balanced_accuracy"]:.3f} '
          f'| cobertura_entre_aceitas={with_evidence}/{len(answerable_accepted)}')


def main():
    cases, rows = run_inference()
    calibration = [r for r in cases if r.split == 'calibration']
    test = [r for r in cases if r.split == 'test']
    best, sweep = calibrate(calibration)
    threshold = best['threshold']
    print('\n=== ABSTENCAO: LIMIAR CALIBRADO SEM ACESSAR O TESTE ===')
    print(f'calibracao={len(calibration)} (sem resposta={sum(not x.answerable for x in calibration)}) '
          f'| teste={len(test)} (sem resposta={sum(not x.answerable for x in test)})')
    print(f'limiar Cross-Encoder: {threshold:.6f} (score bruto, nao probabilidade)')
    print('\n=== COMPARACAO DE DECISOES DE RESPONDER / ABSTER ===')
    for split_name, part in [('CALIBRACAO', calibration), ('TESTE', test)]:
        print(f'-- {split_name} --')
        print_eval('sempre_responde', part, float('-inf'))
        print_eval('com_limiar', part, threshold)
    print('\n=== CASOS SEM RESPOSTA (diagnostico, nao usado para reescolher limiar) ===')
    for c in cases:
        if not c.answerable:
            decision = 'RESPONDER (FALSO POSITIVO)' if decide(c.score, threshold) else 'ABSTER'
            print(f'{c.question_id} [{c.split}] | CE={c.score:.3f} | {decision} | top={c.document_id}')
    for row, case in zip(rows, cases):
        row['threshold'] = threshold
        row['decision'] = 'RESPONDER' if decide(case.score, threshold) else 'ABSTER'
        row['correct_answerability'] = int(decide(case.score, threshold) == case.answerable)
        row['false_answer'] = int(decide(case.score, threshold) and not case.answerable)
        row['false_abstention'] = int(not decide(case.score, threshold) and case.answerable)
    write_csv('abstention_cases.csv', rows)
    write_csv('abstention_thresholds.csv', sweep)
    print('AVISO: valida somente decisao de tentar responder; nao mede factualidade de uma resposta gerada.')
    print('Somente 4 perguntas sem resposta (2 no teste). Limiar exploratorio, nunca politica de seguranca.')
    print('Corpus sintetico, ACL simulada, sem LLM generativo; custos e tempos de carga excluidos.')


if __name__ == '__main__':
    main()
