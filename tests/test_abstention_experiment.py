import math
from src.abstention_experiment import Case, calibrate, confusion, decide, rates, split_questions


def case(name, split, answerable, score):
    return Case(name, split, answerable, score, bool(answerable), 'DOC')


def test_stratified_split_is_disjoint_and_has_both_classes():
    questions = [{'id': f'Q{i:02d}', 'evidence': [{'text':'a'}] if i <= 6 else []}
                 for i in range(1, 11)]
    assignments = split_questions(questions)
    assert len(assignments) == len(questions)
    for label in (True, False):
        ids = [q['id'] for q in questions if bool(q['evidence']) == label]
        assert {assignments[qid] for qid in ids} == {'calibration', 'test'}
    assert assignments == split_questions(list(reversed(questions)))


def test_scores_do_not_define_truth_and_nonfinite_fails_closed():
    assert decide(0.5, 0.5)
    assert not decide(-1.0, 0.0)
    assert not decide(float('nan'), float('-inf'))
    assert not decide(float('inf'), 0.0)


def test_calibration_prefers_separating_threshold():
    rows = [case('A','calibration',True,5), case('B','calibration',True,2),
            case('C','calibration',False,-2), case('D','calibration',False,-5)]
    best, sweep = calibrate(rows)
    assert best['balanced_accuracy'] == 1
    assert best['FP'] == best['FN'] == 0
    assert len(sweep) >= 3


def test_false_positive_and_false_negative_are_counted_separately():
    rows = [case('A','test',True,0.1), case('B','test',True,-2),
            case('C','test',False,0.8), case('D','test',False,-3)]
    counts = confusion(rows, 0)
    assert counts == {'TP':1,'FP':1,'TN':1,'FN':1}
    assert rates(counts)['balanced_accuracy'] == 0.5


def test_calibration_requires_both_classes():
    try:
        calibrate([case('A','calibration',True,0.5)])
    except ValueError:
        pass
    else:
        assert False, 'should reject single-class calibration'
