"""CDS sequence -> 256-dimensional node feature.

Exact canonical k-mer counts, TF-IDF, then a sparse random projection. This is
the procedure described in Sect. 3 of the paper; the two design choices worth
defending are:

**Exact encoding, not hashing.** At k=12 the nucleotide space is 4^12 = 2^24,
small enough to index directly, so no two distinct k-mers share a feature.
A HashingVectorizer at this scale collides a fifth of the vocabulary and the
collisions are invisible afterwards.

**Random projection, not PCA.** The projection is drawn from the feature-space
shape alone and never fitted to the corpus. Nothing about batch order can bias
it, and the saved projection embeds an unseen isolate on identical axes with
nothing refitted — which is what lets a trained model be applied to a genome
that was not in the cohort. A fitted reduction gives neither.

``density`` is set explicitly to ``1/n_components``. scikit-learn's default of
``1/sqrt(n_features)`` is calibrated for dense input; on rows carrying ~1000
non-zeros out of 17 million it lights up a few dozen output dimensions and can
project a short sequence to the zero vector.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict

import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import normalize
from sklearn.random_projection import SparseRandomProjection

__all__ = ["FeatureConfig", "Vectoriser", "fit_vectoriser", "encode_batch"]

K_DNA = 12
K_AA = 4
N_FEAT_DNA = 4 ** K_DNA           # 16_777_216
N_FEAT_AA = 20 ** K_AA            # 160_000
N_FEAT = N_FEAT_DNA + N_FEAT_AA

_DNA_LUT = np.full(256, 255, dtype=np.uint8)
for _i, _b in enumerate(b"ACGT"):
    _DNA_LUT[_b] = _i
    _DNA_LUT[_b + 32] = _i

_AA_ALPHABET = b"ACDEFGHIKLMNPQRSTVWY"
_AA_LUT = np.full(256, 255, dtype=np.uint8)
for _i, _b in enumerate(_AA_ALPHABET):
    _AA_LUT[_b] = _i
    _AA_LUT[_b + 32] = _i

_ACGTN = set("ACGTNacgtn")
_AASET = (set(_AA_ALPHABET.decode()) | set(_AA_ALPHABET.decode().lower())
          | set("XBZJUO*-"))


@dataclass
class FeatureConfig:
    n_components: int = 256
    min_df: int = 1
    max_df_frac: float = 0.99
    seed: int = 0
    l2_output: bool = True
    batch_size: int = 2048


def classify_sequence(seq: str, sample: int = 400) -> str:
    """'dna', 'protein' or 'unknown'.

    A >20 %% rule misfires on DNA carrying IUPAC ambiguity codes, every one of
    which (R, Y, K, M, S, W, H, D, V, N) is also a valid amino-acid letter.
    """
    if not seq:
        return "unknown"
    probe = seq[:sample]
    n = len(probe)
    if sum(c in _ACGTN for c in probe) / n >= 0.90:
        return "dna"
    if sum(c in _AASET for c in probe) / n >= 0.90:
        return "protein"
    return "unknown"


def dna_canonical_kmers(seq: str, k: int = K_DNA) -> np.ndarray:
    """2-bit codes, canonical (min of a window and its reverse complement).

    Canonical so that a gene annotated on either strand gives the same profile.
    Windows overlapping a non-ACGT character are dropped, not joined across the
    gap: joining invents k-mers that are in no genome.
    """
    codes = _DNA_LUT[np.frombuffer(seq.encode("ascii", "ignore"), dtype=np.uint8)]
    n = codes.size - k + 1
    if n <= 0:
        return np.empty(0, dtype=np.int64)
    c = codes.astype(np.int64)
    fwd = np.zeros(n, dtype=np.int64)
    rev = np.zeros(n, dtype=np.int64)
    for j in range(k):
        fwd = fwd * 4 + c[j:j + n]
        rev = rev * 4 + (3 - c[k - 1 - j:k - 1 - j + n])
    bad = (codes == 255).astype(np.int32)
    if bad.any():
        cs = np.concatenate(([0], np.cumsum(bad)))
        keep = (cs[k:] - cs[:-k]) == 0
        fwd, rev = fwd[keep], rev[keep]
        if fwd.size == 0:
            return np.empty(0, dtype=np.int64)
    return np.minimum(fwd, rev)


def protein_kmers(seq: str, k: int = K_AA) -> np.ndarray:
    """Base-20 codes for amino-acid k-mers, offset into the AA block."""
    codes = _AA_LUT[np.frombuffer(seq.encode("ascii", "ignore"), dtype=np.uint8)]
    n = codes.size - k + 1
    if n <= 0:
        return np.empty(0, dtype=np.int64)
    c = codes.astype(np.int64)
    idx = np.zeros(n, dtype=np.int64)
    for j in range(k):
        idx = idx * 20 + np.where(c[j:j + n] == 255, 0, c[j:j + n])
    bad = (codes == 255).astype(np.int32)
    if bad.any():
        cs = np.concatenate(([0], np.cumsum(bad)))
        idx = idx[(cs[k:] - cs[:-k]) == 0]
    return idx + N_FEAT_DNA


def encode(seq: str) -> np.ndarray:
    return protein_kmers(seq) if classify_sequence(seq) == "protein" \
        else dna_canonical_kmers(seq)


def encode_batch(seqs: list) -> sp.csr_matrix:
    indptr = np.zeros(len(seqs) + 1, dtype=np.int64)
    idx_parts, val_parts = [], []
    for i, s in enumerate(seqs):
        codes = encode(s)
        if codes.size:
            uniq, cnt = np.unique(codes, return_counts=True)
        else:
            uniq = np.empty(0, dtype=np.int64)
            cnt = np.empty(0, dtype=np.int64)
        idx_parts.append(uniq)
        val_parts.append(cnt.astype(np.float32))
        indptr[i + 1] = indptr[i] + uniq.size
    indices = np.concatenate(idx_parts) if idx_parts else np.empty(0, np.int64)
    data = np.concatenate(val_parts) if val_parts else np.empty(0, np.float32)
    return sp.csr_matrix((data, indices, indptr), shape=(len(seqs), N_FEAT),
                         dtype=np.float32)


def _remap(X: sp.csr_matrix, remap: np.ndarray, n_keep: int) -> sp.csr_matrix:
    new_idx = remap[X.indices]
    mask = new_idx >= 0
    cs = np.concatenate(([0], np.cumsum(mask, dtype=np.int64)))
    return sp.csr_matrix((X.data[mask], new_idx[mask].astype(np.int64),
                          cs[X.indptr]), shape=(X.shape[0], n_keep),
                         dtype=np.float32)


class Vectoriser:
    """Fitted IDF + feature pruning + projection. Embeds new sequences."""

    def __init__(self, idf, remap, srp, n_keep, cfg: FeatureConfig):
        self.idf, self.remap, self.srp = idf, remap, srp
        self.n_keep, self.cfg = n_keep, cfg

    def transform(self, seqs: list) -> np.ndarray:
        X = encode_batch(seqs)
        X = _remap(X, self.remap, self.n_keep)
        X.data *= self.idf[X.indices]
        X = normalize(X, norm="l2", axis=1, copy=False)
        Z = self.srp.transform(X)
        if self.cfg.l2_output:
            nz = np.linalg.norm(Z, axis=1) > 0
            Z[nz] /= np.linalg.norm(Z[nz], axis=1, keepdims=True)
        return Z.astype(np.float32)

    def save(self, path: str) -> None:
        import joblib
        joblib.dump({"idf": self.idf, "remap": self.remap, "srp": self.srp,
                     "n_keep": self.n_keep, "cfg": asdict(self.cfg),
                     "k_dna": K_DNA, "k_aa": K_AA, "n_features": N_FEAT},
                    path, compress=3)

    @staticmethod
    def load(path: str) -> "Vectoriser":
        import joblib
        d = joblib.load(path)
        return Vectoriser(d["idf"], d["remap"], d["srp"], d["n_keep"],
                          FeatureConfig(**d["cfg"]))


def fit_vectoriser(seqs: dict, cfg: FeatureConfig,
                   log=print) -> tuple:
    """Fit on ``{node_id: sequence}`` and return (Vectoriser, {id: vector}).

    Two passes: document frequency, then transform. Peak memory is one int32
    array of length ``N_FEAT`` (~68 MB) plus the projection, independent of
    corpus size.
    """
    ids = list(seqs)
    n = len(ids)
    if n == 0:
        raise ValueError("no sequences to vectorise")

    df = np.zeros(N_FEAT, dtype=np.int32)
    kinds = {"dna": 0, "protein": 0, "unknown": 0}
    n_empty = 0
    for i in range(0, n, cfg.batch_size):
        chunk = [seqs[c] for c in ids[i:i + cfg.batch_size]]
        for s in chunk:
            kinds[classify_sequence(s)] += 1
        X = encode_batch(chunk)
        np.add.at(df, X.indices, 1)
        n_empty += int((np.diff(X.indptr) == 0).sum())
    n_obs = int((df > 0).sum())
    n_single = int((df == 1).sum())
    log(f"  {n:,} sequences  types={kinds}  empty/too-short={n_empty:,}")
    log(f"  distinct k-mers observed: {n_obs:,} / {N_FEAT:,}"
        f"   seen once: {n_single:,} ({n_single / max(n_obs, 1):.1%})")

    hi = max(1, int(cfg.max_df_frac * n))
    keep = np.where((df >= cfg.min_df) & (df <= hi))[0]
    if keep.size == 0:
        raise RuntimeError(f"min_df={cfg.min_df} pruned every feature")
    n_keep = int(keep.size)
    log(f"  pruning min_df={cfg.min_df} max_df={hi:,}: kept {n_keep:,} "
        f"({n_keep / max(n_obs, 1):.1%})")

    idf = (np.log((n + 1.0) / (df[keep] + 1.0)) + 1.0).astype(np.float32)
    remap = np.full(N_FEAT, -1, dtype=np.int32)
    remap[keep] = np.arange(n_keep, dtype=np.int32)
    del df, keep

    density = 1.0 / cfg.n_components
    srp = SparseRandomProjection(n_components=cfg.n_components, density=density,
                                 dense_output=True, random_state=cfg.seed)
    srp.fit(sp.csr_matrix((1, n_keep), dtype=np.float32))
    log(f"  projection {srp.components_.shape} density={srp.density_:.2e}")

    vec = Vectoriser(idf, remap, srp, n_keep, cfg)
    out, n_zero = {}, 0
    for i in range(0, n, cfg.batch_size):
        chunk_ids = ids[i:i + cfg.batch_size]
        Z = vec.transform([seqs[c] for c in chunk_ids])
        n_zero += int((np.linalg.norm(Z, axis=1) == 0).sum())
        for j, cid in enumerate(chunk_ids):
            out[cid] = Z[j]
    if n_zero:
        log(f"  ! {n_zero:,} all-zero vectors (empty or fully pruned inputs)")
    return vec, out
