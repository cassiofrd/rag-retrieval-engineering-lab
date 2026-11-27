"""Testes unitarios sem carregar modelos ou realizar download."""
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest

from src.rag_end_to_end import (Evidence, ExtractiveGenerator, OllamaGenerator,
                                choose_answer, check_citations, retrieve, selected_context,
                                evidence_from_context)
from src.pipeline import Chunk


def evidence():
    return [Evidence('F1', 'DOC-2026', '2026', 'Prazo de entrega: 30 dias.', ('child1',))]


def test_extract_mode_nao_afirma_suficiencia():
    status, answer, warn = choose_answer(ExtractiveGenerator(), 'Qual prazo?', evidence())
    assert status == 'retrieved_only'
    assert '[F1]' in answer and 'NAO foi verificada' in answer


def test_citacoes_validas_e_invalidas():
    assert check_citations('Prazo 30 dias [F1].', evidence())
    assert not check_citations('Prazo 30 dias [F2].', evidence())
    assert not check_citations('Prazo 30 dias.', evidence())
    assert not check_citations('Fontes [F1] e [F3].', evidence())


def test_llm_sem_fonte_valida_rejeitado():
    bad = Mock()
    bad.generate.return_value = 'Prazo: 12 dias [F99]'
    status, answer, _ = choose_answer(bad, 'Qual prazo?', evidence())
    assert status == 'abstained_invalid_citations'
    assert '12 dias' not in answer


def test_sem_documentos_nao_chama_gerador():
    generator = Mock()
    status, _, _ = choose_answer(generator, 'Pergunta', [])
    assert status == 'abstained_no_sources'
    generator.generate.assert_not_called()


def test_expansao_parent_preserva_acl_e_ano():
    chunks = [Chunk('child1', 'DOC-2026', 'Prazo de entrega: 30 dias.',
                    {'chunk_index': 0})]
    lookup = {'DOC-2026': {'version':'2026', 'as_of':2026,
                           'department':'logistica', 'allowed_groups':['benchmark_readers']}}
    context = selected_context(chunks, lookup, [0], 2026, ('benchmark_readers',))
    assert len(context) == 1
    assert evidence_from_context(context, lookup)[0].document_id == 'DOC-2026'
    with pytest.raises(PermissionError):
        selected_context(chunks, lookup, [0], 2026, ('sem_permissao',))
    with pytest.raises(PermissionError):
        selected_context(chunks, lookup, [0], 2024, ('benchmark_readers',))


def test_retrieve_sem_acl_nao_invoca_encoder():
    chunks = [Chunk('child1','DOC-2026','Prazo', {'chunk_index':0})]
    lookup = {'DOC-2026': {'version':'2026', 'as_of':2026,
                           'department':'logistica', 'allowed_groups':['benchmark_readers']}}
    encoder, reranker = Mock(), Mock()
    with pytest.raises(PermissionError):
        retrieve('Pergunta', 2026, (), chunks, lookup, np.ones((1,384), dtype='float32'),encoder,reranker)
    result, _ = retrieve('Pergunta', 2026, ('outro_grupo',), chunks, lookup,
                         np.ones((1,384),dtype='float32'),encoder,reranker)
    assert result == []
    encoder.encode.assert_not_called()


def test_ollama_nao_permite_endpoint_remoto():
    with pytest.raises(ValueError):
        OllamaGenerator(endpoint='https://exemplo.com/api/generate')

from src.rag_end_to_end import select_scored_candidates, is_model_abstention


def test_contexto_top1_elimina_ruido_e_ordena_por_score():
    assert select_scored_candidates([4, 9, 2], [-1.0, 3.0, 1.0], policy='top1') == [9]
    assert select_scored_candidates([4, 9, 2], [-1.0, 3.0, 1.0], policy='top3') == [9, 2, 4]


def test_contexto_adaptativo_permite_evidencia_multipla_com_gap():
    assert select_scored_candidates([5, 6, 7], [3.0, 2.7, -2.0], policy='adaptive', score_gap=0.5) == [5, 6]
    assert select_scored_candidates([5, 6, 7], [3.0, 2.7, -2.0], policy='adaptive', score_gap=0.5, max_sources=1) == [5]


def test_contexto_rejeita_parametros_invalidos():
    with pytest.raises(ValueError):
        select_scored_candidates([1], [1], score_gap=-1)
    with pytest.raises(ValueError):
        select_scored_candidates([1, 2], [1])
    with pytest.raises(ValueError):
        select_scored_candidates([1], [float('nan')])


def test_abstencao_parafraseada_com_citacao_nao_parece_resposta():
    assert is_model_abstention('Nao ha evidencias suficientes nos documentos fornecidos. [F1]')
    assert is_model_abstention('Nenhuma das fontes fornecidas contém informações sobre o prazo. [F1], [F2]')
    assert not is_model_abstention('O prazo e de 30 dias corridos. [F1]')
    gen = Mock()
    gen.generate.return_value = 'Nenhuma das fontes fornecidas menciona informações específicas. [F1]'
    status, answer, _ = choose_answer(gen, 'Prazo?', evidence())
    assert status == 'abstained_model'


def test_geracao_recebe_somente_contexto_filtrado_por_candidatos():
    from src.rag_end_to_end import run
    from unittest.mock import patch
    e1 = Evidence('F1', 'D1', '2026', 'Prazo 30 dias', ('c1',))
    generator = Mock()
    generator.generate.return_value = 'Prazo 30 dias [F1]'
    with patch('src.rag_end_to_end.retrieve', return_value=([e1], {'retrieval': 1., 'rerank': 2., 'expansion': 3.})) as get:
        result = run('Qual prazo?', 2026, ('benchmark_readers',), [], {}, None, None, None,
                     generator, context_policy='top1')
    get.assert_called_once()
    generator.generate.assert_called_once_with('Qual prazo?', [e1])
    assert result.status == 'generated_unverified'
    assert [e.ref for e in result.evidence] == ['F1']
