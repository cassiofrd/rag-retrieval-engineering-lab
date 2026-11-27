"""Independent synthetic benchmark for PCA compression of embedding vectors.

Run: python -m src.pca_embeddings_experiment
Dependencies: numpy (already used in this RAG project); no cloud/API/model download.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'experiments' / 'pca_embeddings_results.csv'
SEED = 20261124
ORIGINAL_DIMS = 384
LATENT_DIMS = 64
COMPONENTS = (384, 256, 192, 128, 64, 32)


def unit_norm(x: np.ndarray) -> np.ndarray:
    """Normalize vectors on last axis; fail loudly on zero norm."""
    arr = np.asarray(x, dtype=np.float64)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    if np.any(norm <= 1e-12):
        raise ValueError('Zero-length vector cannot be normalized')
    return arr / norm


@dataclass(frozen=True)
class PCAProjection:
    mean: np.ndarray
    components: np.ndarray  # (dimensions, original_dimension)
    explained_variance_ratio: np.ndarray

    def transform(self, x: np.ndarray, dimensions: int) -> np.ndarray:
        if dimensions < 1 or dimensions > self.components.shape[0]:
            raise ValueError('Invalid number of PCA dimensions')
        arr = np.asarray(x, dtype=np.float64)
        if arr.shape[-1] != self.mean.size:
            raise ValueError('Input dimensionality differs from PCA training data')
        return (arr - self.mean) @ self.components[:dimensions].T


def fit_pca(train: np.ndarray) -> PCAProjection:
    """Fit PCA ONLY on a disjoint training collection; no evaluation leakage."""
    train = np.asarray(train, dtype=np.float64)
    if train.ndim != 2 or train.shape[0] < 2:
        raise ValueError('PCA requires at least two training vectors')
    mean = train.mean(axis=0)
    centered = train - mean
    # Eigen-decomposition of feature covariance; economical for 384 dimensions.
    covariance = centered.T @ centered / (train.shape[0] - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(0, eigenvalues[order])
    components = eigenvectors[:, order].T
    total = float(eigenvalues.sum())
    if total <= 0:
        raise ValueError('All training vectors are constant')
    return PCAProjection(mean=mean, components=components,
                         explained_variance_ratio=eigenvalues / total)


def synthetic_vectors(seed: int = SEED):
    """Create train, indexed documents and queries from a latent semantic space.

    Synthetic IDs: each query is a noisy view of one unique indexed document.
    Noise, signal and dimensionality are deliberately controlled; no claim of
    equivalence to real multilingual text embeddings is implied.
    """
    rng = np.random.default_rng(seed)
    projection, _ = np.linalg.qr(rng.normal(size=(ORIGINAL_DIMS, LATENT_DIMS)))
    def sample(count: int) -> np.ndarray:
        semantic = rng.normal(size=(count, LATENT_DIMS))
        # Correlated semantic signal, with moderate independent measurement noise.
        return semantic @ projection.T + rng.normal(scale=0.40, size=(count, ORIGINAL_DIMS))
    train = sample(850)
    documents = sample(260)
    chosen = rng.choice(len(documents), size=120, replace=False)
    queries = documents[chosen] + rng.normal(scale=1.65, size=(len(chosen), ORIGINAL_DIMS))
    return train, documents, queries, chosen


def evaluate_rankings(document_vectors: np.ndarray, query_vectors: np.ndarray,
                      expected_doc_ids: np.ndarray) -> dict:
    docs = unit_norm(document_vectors)
    queries = unit_norm(query_vectors)
    scores = queries @ docs.T
    ranking = np.argsort(-scores, axis=1, kind='stable')
    matches = ranking == expected_doc_ids[:, None]
    ranks = np.argmax(matches, axis=1) + 1
    return {
        'Hit@1': float(np.mean(ranks == 1)),
        'Hit@5': float(np.mean(ranks <= 5)),
        'MRR@10': float(np.mean(np.where(ranks <= 10, 1.0 / ranks, 0.0))),
        'rankings': ranking,
    }


def run(output: Path = OUTPUT) -> list[dict]:
    train, docs, queries, targets = synthetic_vectors()
    fit_start = perf_counter()
    pca = fit_pca(train)
    fit_ms = (perf_counter() - fit_start) * 1000
    base = evaluate_rankings(docs, queries, targets)
    rows = []
    reference_top1 = base['rankings'][:, 0]

    def add_row(name: str, dims: int, dvec: np.ndarray, qvec: np.ndarray, variance: float,
                transform_ms: float) -> None:
        started = perf_counter()
        result = evaluate_rankings(dvec, qvec, targets)
        eval_ms = (perf_counter() - started) * 1000
        rows.append({
            'config': name, 'dims': dims, 'explained_variance': round(variance, 6),
            'Hit@1': round(result['Hit@1'], 4), 'Hit@5': round(result['Hit@5'], 4),
            'MRR@10': round(result['MRR@10'], 4),
            'top1_changed_vs_raw': int(np.count_nonzero(result['rankings'][:, 0] != reference_top1)),
            'vector_storage_kib': round(len(docs) * dims * 4 / 1024, 2),
            'transform_ms': round(transform_ms, 2), 'eval_ms': round(eval_ms, 2),
        })

    add_row('raw_384', 384, docs, queries, 1.0, 0)
    for dims in COMPONENTS:
        began = perf_counter()
        dvec = pca.transform(docs, dims)
        qvec = pca.transform(queries, dims)
        transform_ms = (perf_counter() - began) * 1000
        variance = float(pca.explained_variance_ratio[:dims].sum())
        add_row(f'pca_{dims}', dims, dvec, qvec, variance, transform_ms)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f'PCA — dataset SINTETICO: train={len(train)}, docs={len(docs)}, '
          f'queries={len(queries)}, original_dims={ORIGINAL_DIMS}')
    print(f'PCA ajustado APENAS no treino | fit_ms={fit_ms:.1f}')
    print('=== COMPARACAO PCA (vetores sinteticos, busca vetorial sem reranker) ===')
    for r in rows:
        print(f"{r['config']:9s} | dims={r['dims']:3d} | "
              f"var={r['explained_variance']:.3f} | Hit@1={r['Hit@1']:.3f} | "
              f"Hit@5={r['Hit@5']:.3f} | MRR@10={r['MRR@10']:.3f} | "
              f"top1_changed={r['top1_changed_vs_raw']:3d}/{len(queries)} | "
              f"KiB={r['vector_storage_kib']:.1f}")
    print('OBS: PCA 384 pode diferir do baseline por centralizacao; vetores sao renormalizados apos a projecao.')
    print('OBS: variancia explicada nao mede relevancia; nao extrapolar para embeddings E5 ou producao.')
    print(f'CSV: {output}')
    return rows


if __name__ == '__main__':
    run()
