# RAG Retrieval Engineering Lab — PCA e compressão vetorial

## Objetivo

Isolar a redução de dimensionalidade de vetores por **PCA** e medir seu efeito nos rankings, na cobertura de informação (Hit@1, Hit@5, MRR@10), na variância explicada e no armazenamento bruto em float32.

**Atenção: esta etapa é um experimento matemático com embeddings sintéticos controlados. NÃO utiliza os 36 chunks do E5 e NÃO valida qualidade de recuperação em português.** Isso é intencional: ajustar um PCA de 384 dimensões com apenas 36 vetores do corpus atual teria posto limitado (no máximo 35 componentes não nulos após centralizar) e seria um experimento muito fraco para concluir algo sobre redução para 64/128/256 dimensões.

## Metodologia

- Vetores artificiais de 384 dimensões contendo sinal latente em 64 dimensões e ruído.
- 850 vetores de treinamento: usados **somente** para ajustar média e componentes principais.
- 260 documentos de avaliação: nunca utilizados para ajustar o PCA.
- 120 perguntas sintéticas: versões perturbadas de 120 dos documentos de avaliação. O ID de cada documento de origem fornece o gabarito de relevância.
- Baseline sem PCA (384D) e PCA com 384, 256, 192, 128, 64, 32 dimensões.
- PCA é aplicado **da mesma forma** a documentos e consultas; depois os vetores são normalizados para comparar via cosseno.
- PCA com 384 dimensões não necessariamente coincide com baseline 384D: ambos possuem a mesma dimensão, mas a centralização do PCA pode modificar a geometria do cosseno.
- Métricas sem Cross-Encoder ou ACL: Hit@1, Hit@5, MRR@10, alteração de top 1 e armazenamento de vetores float32. Os tempos são locais e não incluem hospedagem nem custo de busca vetorial.

## Instalação

Não modifica arquivos do projeto. Usa somente `numpy` e `pytest`, já presentes no laboratório.

Extraia o pacote na raiz do repositório, preservando `src/` e `tests/`.

```powershell
python -m pytest -q tests/test_pca_embeddings_experiment.py
python -m src.pca_embeddings_experiment
```

Gera `experiments/pca_embeddings_results.csv`.

## O que observar

1. Diferença entre manter a maior parte da **variância dos vetores** e recuperar o documento correto.
2. Quando reduzir o número de dimensões piora a recuperação e quando o efeito é pequeno.
3. Economia linear de armazenamento vetorial; não inclui textos, índices auxiliares nem compressão dos bancos.
4. Importância de ajustar o PCA com dados independentes para evitar vazamento de avaliação.

## Próxima etapa realista

Construir um corpus de treinamento independente e maior, gerar embeddings E5 para treino, índice e consultas; ajustar PCA **só no treino**; validar no conjunto de perguntas não usado para ajuste ou seleção. Também é possível comparar modelos que oferecem redução dimensional nativa (por exemplo, alguns embeddings Matryoshka), mas **não** truncar arbitrariamente as primeiras dimensões de um E5 Small comum e esperar preservar sua qualidade.
