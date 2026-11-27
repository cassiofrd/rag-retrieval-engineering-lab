from src.evaluate_rag_end_to_end import RecordingOllamaGenerator, inspect_raw
from src.finalize_rag_review import evaluate_reviews


class Fake:
    def generate(self, question, evidences):
        return '30 dias corridos apos a confirmacao.'


def test_raw_recorded_unchanged():
    g = RecordingOllamaGenerator(Fake())
    assert g.generate('Q', []) == '30 dias corridos apos a confirmacao.'
    assert g.raw == '30 dias corridos apos a confirmacao.'


def test_raw_citation_diagnostics():
    evidence = [{'ref':'F1', 'text':'doc'}]
    assert inspect_raw('30 dias', evidence)['raw_missing_citation'] is True
    assert inspect_raw('30 dias [F1]', evidence)['raw_valid_citation'] is True
    assert inspect_raw('30 dias [F9]', evidence)['raw_valid_citation'] is False


def test_reviews_no_invented_accuracy():
    rows = [{'policy':'top1','case_id':'H01','answerable':'True',
             'status':'generated_unverified','manual_review':'PENDENTE'}]
    summary = evaluate_reviews(rows)['top1']
    assert summary['correct_decision_rate_reviewed'] is None
    assert summary['pending'] == 1


def test_review_labels_consistent():
    rows = [
        {'policy':'top1','case_id':'H01','answerable':'True',
         'status':'generated_unverified','manual_review':'CORRETA'},
        {'policy':'top1','case_id':'H09','answerable':'False',
         'status':'abstained_model','manual_review':'ABSTENCAO_CORRETA'},
    ]
    summary = evaluate_reviews(rows)['top1']
    assert summary['correct_decision_rate_reviewed'] == 1.0


def test_invalid_manual_rating_rejected():
    rows = [{'policy':'top1','case_id':'H01','answerable':'True',
             'status':'abstained_invalid_citations','manual_review':'CORRETA'}]
    try:
        evaluate_reviews(rows)
    except ValueError:
        return
    raise AssertionError('Deveria impedir marcacao CORRETA em resposta rejeitada')
