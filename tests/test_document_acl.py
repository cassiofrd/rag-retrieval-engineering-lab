"""Testes locais da funcao de autorizacao: pytest -q tests/test_document_acl.py"""

from copy import deepcopy
from src.document_acl_experiment import is_authorized, load_acl


def test_acesso_permitido_e_negado():
    acl = load_acl()
    assert is_authorized("PAG-2026", "analista_financeiro", acl)
    assert not is_authorized("PAG-2026", "analista_logistica", acl)
    assert is_authorized("PAG-2026", "gestor_corporativo", acl)
    assert not is_authorized("PAG-2026", "visitante", acl)


def test_deny_by_default_documento_ou_usuario_desconhecido():
    acl = load_acl()
    assert not is_authorized("INEXISTENTE", "gestor_corporativo", acl)
    assert not is_authorized("PAG-2026", "usuario_falso", acl)


def test_deny_by_default_acl_ausente_ou_malformada():
    acl = deepcopy(load_acl())
    del acl["documents"]["PAG-2026"]
    assert not is_authorized("PAG-2026", "gestor_corporativo", acl)
    acl["documents"]["PAG-2026"] = {"classification": "confidential"}
    assert not is_authorized("PAG-2026", "gestor_corporativo", acl)


def test_revogacao_de_permissao():
    acl = deepcopy(load_acl())
    assert is_authorized("PAG-2026", "analista_financeiro", acl)
    acl["documents"]["PAG-2026"]["allowed_groups"] = ["management"]
    assert not is_authorized("PAG-2026", "analista_financeiro", acl)
    assert is_authorized("PAG-2026", "gestor_corporativo", acl)


def test_classificacao_nao_concede_acesso():
    acl = deepcopy(load_acl())
    acl["documents"]["PAG-2026"]["classification"] = "public"
    assert not is_authorized("PAG-2026", "analista_logistica", acl)


def test_mesmo_departamento_permissoes_diferentes():
    acl = load_acl()
    assert is_authorized("PAG-2026", "analista_financeiro", acl)
    assert not is_authorized("CON-2026", "analista_financeiro", acl)
    assert is_authorized("CON-2026", "gestor_corporativo", acl)
