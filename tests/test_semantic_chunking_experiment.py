import json
from src.semantic_chunking_experiment import ROOT, snapshot_manuals, semantic_split, sentence_units
from src.benchmark_v3 import eligible_documents


def test_semantic_boundary():
    parts,b=semantic_split(['Entrega normal.', 'Prazo de entrega.', 'Pagamento.'], [.85,.2], .5)
    assert parts==['Entrega normal. Prazo de entrega.', 'Pagamento.']
    assert b[1]['reason']=='semantic'


def test_size_cap_and_preservation():
    units=['abc','def','ghi']; parts,b=semantic_split(units,[.9,.9],.4,7)
    assert parts==['abc def','ghi'] and b[1]['reason']=='size'
    assert ' '.join(parts)==' '.join(units)
    assert semantic_split([],[],.5)==([],[])
    assert all(len(u)<=260 for u in sentence_units('a '*400))


def test_snapshots_and_evidence():
    docs=json.loads((ROOT/'data/corpus_v3.json').read_text(encoding='utf-8'))
    qs=json.loads((ROOT/'data/evaluation_v3.json').read_text(encoding='utf-8'))
    manuals,questions=snapshot_manuals(docs,qs)
    assert len(questions)==34 and sum(bool(q['evidence']) for q in questions)==30
    for year in {q['as_of'] for q in qs}:
        assert {i for d in manuals if d['as_of']==year for i in d['source_ids']}==eligible_documents(docs,year,['benchmark_readers'])
    by_id={m['document_id']:m for m in manuals}
    for q in questions:
        for e in q['evidence']:
            m=by_id[e['document_id']]
            assert m['as_of']==q['as_of'] and m['text'].casefold().count(e['text'].casefold())==1


def test_acl_never_falls_back():
    docs=[dict(document_id='A1',family='A',version='2024',department='x',allowed_groups=['benchmark_readers'],text='Old.'),dict(document_id='A2',family='A',version='2026',department='x',allowed_groups=['other'],text='New.')]
    manuals,_=snapshot_manuals(docs,[dict(as_of=2026,evidence=[])])
    assert not manuals
