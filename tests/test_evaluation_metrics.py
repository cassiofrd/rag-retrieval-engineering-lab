from src.evaluation_metrics import canonical, grade_case, summarize


def sample_case(answerable=True):
    return {'id':'H01','category':'parafrase','answerable':answerable,
        'evidence_document_ids':['ENT-2026'] if answerable else [],
        'required_facts':['30 dias corridos'] if answerable else []}


def sample_result(status='generated_unverified', answer='30 dias corridos [F1]'):
    return {'status':status,'answer':answer,
        'evidence':[{'ref':'F1','document_id':'ENT-2026','text':'Pedidos em 30 dias corridos.'}],
        'metrics_ms':{'total_stages':123}}


def test_normalization():
    assert canonical('Três DÍAS   úteis!') == 'tres dias uteis'


def test_answerable_grounding_proxy():
    r = grade_case(sample_case(), sample_result())
    assert r['retrieval_all_evidence_phrases'] and r['fact_proxy_all']
    assert r['citation_valid_syntax'] and r['citation_covers_all_facts_proxy']


def test_no_citation_does_not_count_as_valid():
    r = grade_case(sample_case(), sample_result(answer='30 dias corridos'))
    assert r['fact_proxy_all'] is True
    assert r['citation_valid_syntax'] is False


def test_abstention_without_answer():
    r = grade_case(sample_case(False), sample_result(status='abstained_model', answer='Sem dados'))
    assert r['abstained'] is True and r['citation_valid_syntax'] is None


def test_multidoc_not_overcredited():
    c = sample_case()
    c['evidence_document_ids'] = ['ENT-2026','URG-2026']
    c['required_facts'] = ['30 dias corridos','48 horas']
    r = grade_case(c, sample_result())
    assert r['retrieval_all_evidence_phrases'] is False
    assert r['fact_proxy_all'] is False
    assert r['citation_covers_all_facts_proxy'] is False


def test_summary_denominators():
    a = grade_case(sample_case(), sample_result())
    b = grade_case(sample_case(False), sample_result(status='abstained_model', answer='Sem evidencias'))
    a['policy'] = b['policy'] = 'top1'
    s = summarize([a,b])[0]
    assert s['answerable_accept_rate'] == 1
    assert s['unanswerable_abstain_rate'] == 1
    assert s['manual_factual_accuracy'] is None
