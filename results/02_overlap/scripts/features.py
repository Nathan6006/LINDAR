"""Count / binary Morgan fingerprints (radius 2, 2048 bits) with a per-SMILES on-disk cache (outputs/cache, re-creatable)."""
import hashlib
import os

import numpy as np

from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator as rfg

RDLogger.DisableLog("rdApp.*")

CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "cache")


def _key(smiles_list, kind, n_bits, radius):
    h = hashlib.sha256(("|".join(smiles_list) + f"#{kind}#{n_bits}#{radius}")
                       .encode()).hexdigest()[:16]
    return os.path.join(CACHE, f"{kind}_{radius}_{n_bits}_{h}.npy")


def morgan_matrix(smiles_list, counts=False, n_bits=2048, radius=2, verbose=True):
    """One row per input SMILES (duplicates recomputed from a per-SMILES cache)."""
    os.makedirs(CACHE, exist_ok=True)
    path = _key(smiles_list, "cnt" if counts else "bin", n_bits, radius)
    if os.path.exists(path):
        if verbose:
            print(f"[features] cache hit {os.path.basename(path)}")
        return np.load(path)
    gen = rfg.GetMorganGenerator(radius=radius, fpSize=n_bits,
                                 countSimulation=False)
    per = {}
    for s in set(smiles_list):
        m = Chem.MolFromSmiles(s) if s else None
        if m is None:
            per[s] = np.zeros(n_bits, dtype=np.float32)
            continue
        if counts:
            fp = gen.GetCountFingerprintAsNumPy(m).astype(np.float32)
        else:
            fp = gen.GetFingerprintAsNumPy(m).astype(np.float32)
        per[s] = fp
    X = np.vstack([per[s] for s in smiles_list]).astype(np.float32)
    np.save(path, X)
    if verbose:
        nz = (X != 0).sum(axis=1)
        print(f"[features] {'counts' if counts else 'binary'} ECFP{2*radius}: "
              f"{X.shape}, mean nonzero bits {nz.mean():.1f}")
    return X
