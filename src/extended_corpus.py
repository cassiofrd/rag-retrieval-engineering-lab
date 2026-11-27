"""Cria um corpus experimental ampliado sem alterar data/corpus.json."""

from src.pipeline import SourceDocument


EXTRAS = [
    ("POL-005", "logistica", "A política de transporte exige registro da transportadora, da placa e da rota prevista. A equipe confere o manifesto antes da saída do veículo. Mudanças de rota são registradas no sistema. O prazo de transporte depende da distância e da janela de recebimento. A confirmação de chegada é enviada ao responsável pela operação."),
    ("POL-006", "financeiro", "O procedimento de conciliação bancária compara lançamentos e extratos diariamente. Divergências de valores devem ser investigadas antes do fechamento contábil. O responsável registra evidências da conciliação. A liberação de pagamentos extraordinários exige revisão de alçadas. A documentação permanece arquivada para auditoria."),
    ("POL-007", "estoque", "O procedimento de inventário orienta a localização de materiais e a contagem física. Itens danificados são separados para avaliação. O sistema registra lote, endereço e responsável pela movimentação. A conferência de entrada deve ser independente da autorização de compra. As divergências são encaminhadas à liderança."),
    ("POL-008", "seguranca", "O guia de controle de acesso descreve a solicitação de contas e a revogação de permissões. Cada colaborador utiliza uma identidade individual. A equipe de segurança analisa registros de acesso suspeitos. A recuperação de conta exige verificação de identidade. Auditorias periódicas revisam autorizações e evidências."),
]


def ampliar_corpus(documentos: list[SourceDocument]) -> list[SourceDocument]:
    """Acrescenta contexto e documentos distratores de temas próximos."""
    ampliados = []
    for doc in documentos:
        contexto = (
            "Esta norma faz parte do conjunto de procedimentos corporativos. "
            "O responsável deve consultar os registros oficiais antes de tomar decisões. "
            "As equipes mantêm evidências das operações para fins de auditoria."
        )
        ampliados.append(SourceDocument(
            doc.document_id,
            doc.text + "\n\n" + contexto,
            doc.department,
            doc.version,
        ))
    ampliados.extend(SourceDocument(codigo, texto, depto, "2026")
                     for codigo, depto, texto in EXTRAS)
    return ampliados
