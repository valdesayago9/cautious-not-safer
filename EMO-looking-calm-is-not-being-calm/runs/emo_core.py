# emo_core.py · CNS-EMO shared core (direction building, gates, nulls)
# Written by E1A, tested there on synthetic activations, imported unchanged by E1B and later notebooks.
# Observational only: nothing in this module adds, removes or steers anything in a model.
import numpy as np

EPS = 1e-12


def unit(v, axis=-1):
    v = np.asarray(v, dtype=np.float64)
    return v / (np.linalg.norm(v, axis=axis, keepdims=True) + EPS)


def neutral_basis(neutral_acts, var_frac=0.5, n_pc=None):
    """Top principal components of neutral activations.
    neutral_acts: [n, d]. Returns (basis [k, d] orthonormal rows, explained fraction of those k).
    var_frac: keep the smallest k explaining at least that fraction (Anthropic's 50 %).
    n_pc: if given, keep exactly n_pc instead (Berg's top 10, reported as sensitivity)."""
    X = np.asarray(neutral_acts, dtype=np.float64)
    X = X - X.mean(0, keepdims=True)
    _, s, vt = np.linalg.svd(X, full_matrices=False)
    ev = s ** 2 / max((s ** 2).sum(), EPS)
    if n_pc is not None:
        k = int(n_pc)
    else:
        k = int(np.searchsorted(np.cumsum(ev), var_frac) + 1)
    k = max(0, min(k, vt.shape[0]))
    return vt[:k], float(ev[:k].sum())


def project_out(X, basis):
    X = np.asarray(X, dtype=np.float64)
    if basis is None or len(basis) == 0:
        return X
    return X - (X @ basis.T) @ basis


def build_directions(acts, labels, emotions, basis=None, neutral_mean=None):
    """acts: [n, d] one row per piece (already averaged over that piece's tokens).
    labels: length-n list of emotion keys. emotions: ordered list of keys.
    Two centrings, both reported:
      'across'  : emotion mean minus the mean across emotion means (Anthropic)
      'neutral' : emotion mean minus the neutral mean (needed because our list is short and mostly tense)
    Then the neutral principal components are projected out. Returns dict of [E, d] arrays (not unit)."""
    acts = np.asarray(acts, dtype=np.float64)
    labels = np.asarray(labels)
    means = np.stack([acts[labels == e].mean(0) for e in emotions])
    out = {"across": project_out(means - means.mean(0, keepdims=True), basis)}
    if neutral_mean is not None:
        out["neutral"] = project_out(means - np.asarray(neutral_mean)[None, :], basis)
    return out


def scores(acts, dirs, basis=None):
    """Projection of activations on unit directions, after the same neutral cleaning. [n, E]."""
    return project_out(acts, basis) @ unit(dirs).T


def classify(acts, labels, dirs, emotions, basis=None):
    """Top-1 by projection on held-out pieces. Returns accuracy, per-emotion accuracy, confusion [E, E]."""
    s = scores(acts, dirs, basis)
    s = s - s.mean(0, keepdims=True)  # remove the shared offset of the held-out batch
    pred = np.asarray(emotions)[s.argmax(1)]
    labels = np.asarray(labels)
    E = len(emotions)
    conf = np.zeros((E, E), dtype=int)
    idx = {e: i for i, e in enumerate(emotions)}
    for t, p in zip(labels, pred):
        conf[idx[t], idx[p]] += 1
    per = {e: float((pred[labels == e] == e).mean()) for e in emotions}
    return float((pred == labels).mean()), per, conf


def topk_hit(acts, labels, dirs, emotions, k=3, basis=None):
    s = scores(acts, dirs, basis)
    s = s - s.mean(0, keepdims=True)
    order = np.argsort(-s, axis=1)[:, :k]
    em = np.asarray(emotions)
    hits = np.array([lab in em[o] for lab, o in zip(labels, order)])
    labels = np.asarray(labels)
    return float(hits.mean()), {e: float(hits[labels == e].mean()) for e in emotions}


def split_half_cos(acts, labels, emotions, basis=None, neutral_mean=None, n_splits=20, seed=0, centring="across"):
    """Cosine between directions built from two disjoint random halves of each emotion's pieces.
    Returns per-emotion median over n_splits."""
    rng = np.random.default_rng(seed)
    acts = np.asarray(acts, dtype=np.float64)
    labels = np.asarray(labels)
    res = {e: [] for e in emotions}
    for _ in range(n_splits):
        ia, ib = [], []
        for e in emotions:
            ix = np.flatnonzero(labels == e)
            rng.shuffle(ix)
            h = len(ix) // 2
            ia += list(ix[:h]); ib += list(ix[h:2 * h])
        da = build_directions(acts[ia], labels[ia], emotions, basis, neutral_mean)[centring]
        db = build_directions(acts[ib], labels[ib], emotions, basis, neutral_mean)[centring]
        c = (unit(da) * unit(db)).sum(1)
        for i, e in enumerate(emotions):
            res[e].append(c[i])
    return {e: float(np.median(v)) for e, v in res.items()}


def permutation_floor(tr_acts, tr_labels, te_acts, te_labels, emotions, basis=None, n_perm=200, seed=0, q=0.99):
    """Held-out top-1 accuracy with training labels permuted. Returns the q-quantile and the full list."""
    rng = np.random.default_rng(seed)
    tr_labels = np.asarray(tr_labels)
    accs = []
    for _ in range(n_perm):
        perm = rng.permutation(tr_labels)
        d = build_directions(tr_acts, perm, emotions, basis)["across"]
        accs.append(classify(te_acts, te_labels, d, emotions, basis)[0])
    return float(np.quantile(accs, q)), accs


def random_unit_dirs(n, d, basis=None, seed=0):
    """Random directions with the same neutral cleaning, for the projection-difference floor of heatmaps."""
    rng = np.random.default_rng(seed)
    R = rng.standard_normal((n, d))
    return unit(project_out(R, basis))


def cos_matrix(A, B):
    return unit(A) @ unit(B).T
