# RAG Retrieval Engineering Lab

Laboratório local para estudar chunking, embeddings, metadados, busca vetorial e avaliação de recuperação. **Sem recursos Azure ou chamadas pagas de API.**

## Requisitos
- Python 3.10+
- Recomenda-se ambiente virtual.

## Instalação (PowerShell)
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Primeiro experimento
```powershell
python -m src.experiment
```
Na primeira execução o `sentence-transformers` baixa o modelo público `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (requer internet). Depois a geração de embeddings acontece localmente, sem cobrança por token. O tamanho do download/uso de memória depende da versão do modelo.

Compare duas políticas de chunking (`paragraphs`, `sentences`) sobre documentos de exemplo; o script mostra trechos recuperados e `Recall@3`. A base de exemplo é minúscula: as métricas são **didáticas, não resultados significativos**.

## Próximas etapas
1. Adicionar PDFs próprios ao `data/raw` e criar extrator de texto.
2. Comparar divisões por tokens, recursive e estrutura de seções.
3. Definir conjunto de perguntas e evidências relevantes anotadas manualmente (golden dataset).
4. Integrar FAISS e avaliar Recall@K, MRR e nDCG.
5. Opcionalmente criar adaptador para Azure AI Search **após** confirmar custos.

## Privacidade
Não envie documentos corporativos, segredos, tokens ou arquivos `.env` para GitHub. O `.gitignore` exclui `data/raw` e `data/processed`.
