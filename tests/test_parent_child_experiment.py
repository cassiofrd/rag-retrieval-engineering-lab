import pytest
from src.pipeline import Chunk
from src.parent_child_experiment import build_parents, expand_context, context_metrics


def fixture():
    manuals={d:dict(document_id=d,department='financeiro',version=str(y),as_of=y,allowed_groups=[g])
             for d,y,g in [('a',2026,'finance'),('b',2024,'finance'),('c',2026,'other')]}
    children=[Chunk(str(i),d,t,dict(chunk_index=j)) for i,(d,j,t) in enumerate([
        ('a',0,'Pagamento em 30 dias.'),('a',1,'Contagem após aprovação.'),
        ('a',2,'Transferência bancária.'),('b',0,'Pagamento em 45 dias.'),('c',0,'Confidencial.')])]
    return children,manuals


def test_grouping_and_cap():
    c,m=fixture(); p,l=build_parents(c,m,55)
    assert len(l)==len(c)
    assert l['0']==l['1'] and l['1']!=l['2']
    assert all(len(x.text)<=55 for x in p.values())
    assert all(len({z.document_id for z in c if z.id in x.metadata['child_ids']})==1 for x in p.values())


def test_dedup_and_context_gain():
    c,m=fixture(); p,l=build_parents(c,m,55)
    ctx=expand_context(c[:2],p,l,m,2026,['finance'])
    assert len(ctx)==1
    q=dict(evidence=[dict(document_id='a',text='30 dias'),dict(document_id='a',text='após aprovação')])
    assert context_metrics(c[:1],q)['AllEvidence@3']==0
    assert context_metrics(ctx,q)['AllEvidence@3']==1


def test_deny_wrong_year_or_group():
    c,m=fixture(); p,l=build_parents(c,m,55)
    for selected in ([c[3]],[c[4]],[c[0]]):
        with pytest.raises(PermissionError):
            expand_context(selected,p,l,m,2026,[] if selected==[c[0]] else ['finance'])


def test_mismatched_parent_or_revoked_acl():
    c,m=fixture(); p,l=build_parents(c,m,55)
    bad=dict(l, **{'0':l['3']})
    with pytest.raises(PermissionError):
        expand_context(c[:1],p,bad,m,2026,['finance'])
    m['a']['allowed_groups']=['other']
    with pytest.raises(PermissionError):
        expand_context(c[:1],p,l,m,2026,['finance'])
