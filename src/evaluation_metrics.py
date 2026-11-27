"""Métricas sem dependências de modelos para avaliação exploratória de RAG.

Os verificadores textuais são proxies fracas: não certificam factualidade.
"""
from __future__ import annotations
import re
import unicodedata
from collections import defaultdict


def canonical(text: str) -> str:
    s = unicodedata.normalize('NFKD', text.casefold())
    s = ''.join(c for c in s if not unicodedata.combining(c))
    return ' '.join(re.findall(r'\w+', s, flags=re.UNICODE))


def fraction(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def grade_case(case: dict, result: dict) -> dict:
    """Somente avaliadores automáticos transparentes, sem uso do gabarito no RAG.

    result: status, answer, evidence (lista de {ref,document_id,text}), metrics_ms.
    """
    answer = str(result.get('answer', ''))
    status = str(result.get('status', ''))
    evidence = result.get('evidence', [])
    expected = set(case['evidence_document_ids'])
    selected = {str(e['document_id']) for e in evidence}
    context_text = ' '.join(canonical(str(e.get('text', ''))) for e in evidence)
    evidence_phrase_hits = [canonical(phrase) in context_text for phrase in case['required_facts']]
    abstained = status.startswith('abstained_')
    answerable = bool(case['answerable'])
    normalized_answer = canonical(re.sub(r'\[F\d+\]', ' ', answer))
    facts = case['required_facts']
    fact_hits = [canonical(fact) in normalized_answer for fact in facts]
    labels = re.findall(r'\[F(\d+)\]', answer)
    refs = {str(e['ref']) for e in evidence}
    citation_valid = bool(labels) and all(('F' + x) in refs for x in labels)
    # Para multiple-evidence, uma citação pode ser válida sem cobrir todas as fontes.
    citation_docs = {str(e['document_id']) for e in evidence if str(e['ref']) in {'F' + x for x in labels}}
    return {
        'case_id': case['id'], 'category': case['category'], 'answerable': answerable,
        'status': status, 'abstained': abstained,
        'retrieval_all_evidence_phrases': all(evidence_phrase_hits) if answerable else None,
        'retrieval_any_evidence_phrases': any(evidence_phrase_hits) if answerable else None,
        'expected_source_documents': sorted(expected), 'selected_manuals': sorted(selected),
        'context_texts': [str(e.get('text', '')) for e in evidence],
        'fact_proxy_all': bool(facts) and all(fact_hits) if answerable and not abstained else False,
        'fact_proxy_count': sum(fact_hits) if answerable and not abstained else 0,
        'fact_proxy_total': len(facts),
        'citation_valid_syntax': citation_valid if not abstained else None,
        'citation_covers_all_facts_proxy': all(
            any(canonical(fact) in canonical(str(e.get('text', ''))) and
                str(e['ref']) in {'F' + x for x in labels} for e in evidence)
            for fact in facts) if answerable and not abstained else None,
        'answer': answer,
        'retrieval_ms': result.get('metrics_ms', {}).get('retrieval'),
        'rerank_ms': result.get('metrics_ms', {}).get('rerank'),
        'generation_ms': result.get('metrics_ms', {}).get('generation'),
        'total_stages_ms': result.get('metrics_ms', {}).get('total_stages'),
        'manual_review': 'PENDENTE',
        'manual_notes': ''
    }


def summarize(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[row['policy']].append(row)
    output = []
    for policy, samples in groups.items():
        answerable = [r for r in samples if r['answerable']]
        unanswerable = [r for r in samples if not r['answerable']]
        accepted = [r for r in answerable if not r['abstained']]
        output.append({
            'policy': policy, 'n': len(samples), 'n_answerable': len(answerable), 'n_unanswerable': len(unanswerable),
            'retrieval_all_evidence_rate': fraction(sum(r['retrieval_all_evidence_phrases'] is True for r in answerable), len(answerable)),
            'answerable_accept_rate': fraction(len(accepted), len(answerable)),
            'unanswerable_abstain_rate': fraction(sum(r['abstained'] for r in unanswerable), len(unanswerable)),
            'accepted_fact_proxy_rate': fraction(sum(r['fact_proxy_all'] is True for r in accepted), len(accepted)),
            'accepted_valid_citation_rate': fraction(sum(r['citation_valid_syntax'] is True for r in accepted), len(accepted)),
            'avg_total_stages_ms': round(sum((r['total_stages_ms'] or 0) for r in samples) / len(samples), 1) if samples else None,
            'raw_missing_citation_count': sum(
                r.get('raw_missing_citation') is True for r in answerable),
            'rejected_invalid_citations_count': sum(
                r['status'] == 'abstained_invalid_citations' for r in answerable),
            'raw_facts_proxy_on_rejected_count': sum(
                r['status'] == 'abstained_invalid_citations' and
                r.get('raw_contains_required_facts_proxy') is True for r in answerable),
            'manual_factual_accuracy': None,
        })
    return output
