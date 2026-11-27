import json
from pathlib import Path
from src.benchmark_v3 import eligible_documents, evidence_sets, metrics, fuse
from src.pipeline import SourceDocument, make_chunks
ROOT=Path(__file__).resolve().parent.parent

def test_corpus_and_evidence():
    docs=json.loads((ROOT/'data/corpus_v3.json').read_text(encoding='utf-8'))
    qs=json.loads((ROOT/'data/evaluation_v3.json').read_text(encoding='utf-8'))
    assert len({d['document_id'] for d in docs})==len(docs)==38
    assert len({q['id'] for q in qs})==len(qs)==34
    assert sum(not q['evidence'] for q in qs)==4
    for q in qs:
        allowed=eligible_documents(docs,q['as_of'],['benchmark_readers'])
        chunks=[c for d in docs if d['document_id'] in allowed for c in make_chunks(SourceDocument(d['document_id'],d['text'],d['department'],d['version']),'recursive',chunk_size=260,chunk_overlap=50)]
        assert all(evidence_sets(chunks,q)),q['id']

def test_version_and_acl():
    docs=[dict(family='A',version=2024,document_id='old',allowed_groups=['g']),dict(family='A',version=2026,document_id='new',allowed_groups=['other'])]
    assert eligible_documents(docs,2026,['g'])==set()
    assert eligible_documents(docs,2024,['g'])=={'old'}
    assert eligible_documents(docs,2024,[])==set()

def test_metrics():
    m=metrics([0,1,2,3],[{1},{3}]); assert m['MRR@10']==.5 and m['EvidenceCoverage@3']==.5 and m['AllEvidence@10']==1
    assert metrics([0],[])['Hit@1'] is None

def test_fusion():
    assert fuse([0,1,2],[1,2,0])[0]==1
