"""Avaliação exploratória de RAG; execute da raiz do projeto.

python -m src.evaluate_rag_end_to_end --generator extractive --policies top1 top3 adaptive
python -m src.evaluate_rag_end_to_end --generator ollama --policies top1 top3 adaptive
python -m src.evaluate_rag_end_to_end --generator ollama --limit 3

Respostas e gabarito ficam separados: gabarito nunca entra no prompt nem no retrieve.
"""
from __future__ import annotations
import argparse
import csv
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from time import perf_counter
from dataclasses import asdict
import re

from src.evaluation_metrics import canonical, grade_case, summarize

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / 'data' / 'evaluation_heldout_v1.json'
OUT = ROOT / 'experiments'


class RecordingOllamaGenerator:
    """Captura a resposta original sem alterar sua passagem ao validador do RAG.

    Usado SOMENTE com Ollama. Nao altera a escolha de contexto, prompt,
    citacoes ou as regras de abstencao do pipeline principal.
    """
    def __init__(self, inner):
        self.inner = inner
        self.raw = None

    def generate(self, question, evidences):
        self.raw = None
        self.raw = self.inner.generate(question, evidences)
        return self.raw


def inspect_raw(raw: str | None, evidences: list[dict]) -> dict:
    """Diagnostico SINTATICO da resposta bruta (nao verifica factualidade)."""
    if raw is None:
        return {'raw_has_citation': None, 'raw_valid_citation': None,
                'raw_missing_citation': None, 'raw_cited_refs': []}
    labels = re.findall(r'\[F(\d+)\]', raw)
    allowed = {str(e['ref']) for e in evidences}
    cited = ['F' + n for n in labels]
    return {'raw_has_citation': bool(cited),
            'raw_valid_citation': bool(cited) and all(x in allowed for x in cited),
            'raw_missing_citation': not bool(cited), 'raw_cited_refs': cited}


def load_cases(path: Path) -> list[dict]:
    cases = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(cases, list) or not cases:
        raise ValueError('Dataset precisa ser uma lista nao vazia.')
    ids = set()
    for c in cases:
        if not isinstance(c, dict) or not {'id', 'question', 'as_of', 'answerable', 'evidence_document_ids', 'required_facts', 'category'} <= c.keys():
            raise ValueError('Caso sem campos obrigatorios')
        if c['id'] in ids:
            raise ValueError('ID duplicado no dataset')
        ids.add(c['id'])
        if not c['question'].strip() or not isinstance(c['as_of'], int) or not isinstance(c['answerable'], bool):
            raise ValueError('Pergunta, ano ou answerable invalidos')
        if not isinstance(c['evidence_document_ids'], list) or not isinstance(c['required_facts'], list):
            raise ValueError('Listas de evidencias/fatos invalidas')
        if c['answerable'] and (not c['evidence_document_ids'] or not c['required_facts']):
            raise ValueError('Caso respondivel exige documentos e fatos')
        if not c['answerable'] and (c['evidence_document_ids'] or c['required_facts']):
            raise ValueError('Caso sem resposta nao deve ter evidencias')
    return cases


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    cols = list(rows[0])
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in row.items()})


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--generator', choices=['ollama', 'extractive'], default='extractive')
    p.add_argument('--policies', nargs='+', choices=['top1','top3','adaptive'], default=['top1', 'top3', 'adaptive'])
    p.add_argument('--dataset', type=Path, default=DEFAULT_DATASET)
    p.add_argument('--limit', type=int, default=None, help='Smoke test; NAO e avaliacao final')
    p.add_argument('--ollama-model', default='qwen2.5:3b')
    p.add_argument('--score-gap', type=float, default=.75)
    p.add_argument('--verbose', action='store_true', help='Exibe o debug original do gerador')
    args = p.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        p.error('--limit deve ser positivo')
    cases = load_cases(args.dataset)
    if args.limit is not None:
        cases = cases[:args.limit]
    # Importacao tardia: testes de metricas nao necessitam dependencias pesadas.
    from src.rag_end_to_end import (DEFAULT_GROUPS, E5, ExtractiveGenerator,
        OllamaGenerator, build_or_load_index, demo_data, run)
    from src.embedding_models_experiment import MODELS, prepare_frozen_chunks
    from sentence_transformers import SentenceTransformer, CrossEncoder

    print(f'Preparando corpus e modelos UMA vez | {len(cases)} perguntas | politicas={args.policies}')
    manuals, _ = demo_data()
    lookup = {doc['document_id']: doc for doc in manuals}
    base = SentenceTransformer(MODELS['baseline'].model_id)
    chunks = prepare_frozen_chunks(manuals, base)
    encoder = SentenceTransformer(E5.model_id)
    vectors = build_or_load_index(chunks, lookup, encoder)
    reranker = CrossEncoder('cross-encoder/mmarco-mMiniLMv2-L12-H384-v1', max_length=512)
    generator = (RecordingOllamaGenerator(OllamaGenerator(args.ollama_model))
                 if args.generator == 'ollama' else ExtractiveGenerator())
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for policy in args.policies:
        for case in cases:
            elapsed = perf_counter()
            try:
                if args.verbose:
                    response = run(case['question'], case['as_of'], DEFAULT_GROUPS, chunks, lookup,
                                   vectors, encoder, reranker, generator,
                                   context_policy=policy, score_gap=args.score_gap)
                else:
                    with redirect_stdout(StringIO()):
                        response = run(case['question'], case['as_of'], DEFAULT_GROUPS, chunks, lookup,
                                       vectors, encoder, reranker, generator,
                                       context_policy=policy, score_gap=args.score_gap)
                data = asdict(response)
                row = grade_case(case, data)
                row.update({'policy': policy, 'error': '', 'wall_time_ms': round((perf_counter()-elapsed)*1000, 1)})
            except Exception as exc:
                # Falhas nao contam como abstenções corretas. Interromper por padrao evita metricas enganosas.
                print(f'ERRO {policy} {case["id"]}: {type(exc).__name__}: {exc}')
                print('Execucao interrompida; confira logs/Ollama e execute novamente.')
                raise
            raw = generator.raw if isinstance(generator, RecordingOllamaGenerator) else None
            raw_info = inspect_raw(raw, data['evidence'])
            row.update(raw_info)
            row['raw_answer'] = raw if raw is not None else ''
            row['raw_contains_required_facts_proxy'] = (
                all(canonical(f)
                    in canonical(raw or '')
                    for f in case['required_facts'])
                if raw is not None and case['answerable'] else None)
            row['failure_category'] = (
                'REJEITADA_CITACAO' if row['status'] == 'abstained_invalid_citations'
                else 'ABSTENCAO_MODELO' if row['status'] == 'abstained_model'
                else 'ACEITA_NAO_VERIFICADA' if row['status'].startswith('generated_')
                else 'SOMENTE_RETRIEVAL' if row['status'] == 'retrieved_only'
                else row['status'])
            rows.append(row)
            print(f'{policy:8} {case["id"]}: {row["status"]:32} '
                  f'evidencias={row["retrieval_all_evidence_phrases"]} fatos_proxy={row["fact_proxy_all"]} '
                  f'tempo={row["wall_time_ms"]:.0f}ms')
    # Modo extractive não produz respostas: as métricas de geração ficam indisponíveis.
    summary = summarize(rows)
    if args.generator == 'extractive':
        for item in summary:
            for key in ('answerable_accept_rate','unanswerable_abstain_rate','accepted_fact_proxy_rate','accepted_valid_citation_rate'):
                item[key] = None
    # Incluir identificadores de experimento em todas as linhas.
    for item in summary:
        item['generator'] = args.generator
        item['partial_sample'] = args.limit is not None
    write_csv(OUT/'rag_e2e_cases.csv', rows)
    write_csv(OUT/'rag_e2e_summary.csv', summary)
    # Revisão humana deve usar o texto das evidências e a resposta. CSV de revisão completo:
    review = []
    for row in rows:
        review.append({k: row[k] for k in ('policy','case_id','category','answerable','expected_source_documents',
            'selected_manuals','context_texts','answer','status','raw_answer','failure_category',
            'raw_has_citation','raw_valid_citation','raw_contains_required_facts_proxy',
            'manual_review','manual_notes')})
    write_csv(OUT/'rag_e2e_manual_review.csv', review)
    print('\n=== RESUMO EXPLORATORIO ===')
    for s in summary:
        print(s)
    print('CSV:', OUT/'rag_e2e_cases.csv')
    print('CSV:', OUT/'rag_e2e_summary.csv')
    print('CSV:', OUT/'rag_e2e_manual_review.csv')
    print('REVISAO: raw_answer preserva a resposta ANTES da validacao; examine H01-H08.')
    print('ATENCAO: executar novamente sobrescreve os CSVs; guarde um backup antes de anotar.')
    print('LIMITACOES: corpus sintetico ja conhecido no desenvolvimento; perguntas novas, mas nao avaliacao externa independente.')
    print('Verificacao de fatos por substring e citacoes por sintaxe NAO garantem factualidade.')
    if args.generator == 'extractive':
        print('Modo extractive: use somente metricas de recuperacao. Para avaliar geracao, selecione --generator ollama.')

if __name__ == '__main__':
    main()
