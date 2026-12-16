"""Disposable, per-photo cache. The JPEG and the gallery manifest remain authoritative."""
import hashlib
import io
import json
import logging
import os
import tempfile
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from PIL import Image

from src.pipeline import SearchEngine

log = logging.getLogger(__name__)


def _valid(engine, rep, vector):
    if rep in engine.indexes:
        flat = engine.indexes[rep]
        binary = flat.metric == "hamming"
        width = flat.index.d // 8 if binary else flat.index.d
    else:  # CLIP for a tags-only gallery
        binary = False
        width = next(iter(engine.taggers.values())).text_emb.shape[1]
    return (vector.shape == (1, width) and vector.dtype == (np.uint8 if binary else np.float32)
            and np.isfinite(vector).all())


def restore_photo(engine: SearchEngine, path: Path, image_id: int, batch=None) -> None:
    data = path.read_bytes()
    reps = sorted(engine.image_reps())
    if not reps:
        raise ValueError("no gallery indexes available")
    # Bump the schema when changing image preprocessing or encoder semantics.
    settings = [1, engine.cfg["preprocess"], {r: engine.cfg["models"][r] for r in reps}]
    digest = hashlib.sha256(data)
    digest.update(json.dumps(settings, sort_keys=True).encode())
    key = digest.hexdigest()
    cache = path.parent.parent / "vectors" / f"{image_id}.npz"
    try:
        with np.load(cache, allow_pickle=False) as saved:
            if saved["key"].item() != key:
                raise ValueError("stale cache")
            vectors = {r: saved[r] for r in reps}
            if not all(_valid(engine, r, v) for r, v in vectors.items()):
                raise ValueError("incompatible vectors")
    except (OSError, ValueError, KeyError, EOFError, BadZipFile, TypeError):
        with Image.open(io.BytesIO(data)) as image:
            vectors = engine.encode_image(image)
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=cache.parent, delete=False) as tmp:
                temp = Path(tmp.name)
            try:
                with temp.open("wb") as out:
                    np.savez(out, key=key, **vectors)
                os.replace(temp, cache)
            finally:
                temp.unlink(missing_ok=True)
        except OSError:
            log.warning("Could not persist vectors for %s", image_id, exc_info=True)
    if batch is None:
        engine.add_vectors(vectors, image_id)
    else:
        batch.append((image_id, vectors))
