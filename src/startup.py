"""Demo-only initialization. Offline evaluation never writes these caches."""
import hashlib
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image

from src.config import resolve_path
from src.pipeline import tag_variant

log = logging.getLogger(__name__)


def gallery_files(cfg):
    """Cache only IDs and file locations, never deserialize executable objects."""
    manifest = resolve_path(cfg, "data") / "gallery.json"
    if not manifest.exists():
        return {}
    data = manifest.read_bytes()
    key = hashlib.sha256(data).hexdigest()
    cache = resolve_path(cfg, "cache") / "demo" / "locations-v1.json"
    coco = manifest.parent / "train2017"
    holidays = resolve_path(cfg, "holidays") / "jpg"

    def expand(rows):
        return {int(i): (holidays if source == "holidays" else coco) / name
                for i, source, name in rows}

    try:
        saved = json.loads(cache.read_bytes())
        if saved["sha256"] == key:
            return expand(saved["rows"])
    except (OSError, KeyError, TypeError, ValueError):
        pass
    compact = [(r["image_id"], r.get("source"), r["file_name"]) for r in json.loads(data)]
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        temp = NamedTemporaryFile(dir=cache.parent, delete=False)
        try:
            with temp:
                temp.write(json.dumps({"sha256": key, "rows": compact}).encode())
            os.replace(temp.name, cache)
        finally:
            Path(temp.name).unlink(missing_ok=True)
    except OSError:
        log.warning("Gallery metadata cache unavailable", exc_info=True)
    return expand(compact)


def check_weights(cfg):
    """Offline preflight in a separate process, one configured encoder at a time."""
    import numpy as np
    from src.encoders import get_encoder

    for name in ("clip", "siglip", "dinov2"):
        try:
            encoder = get_encoder(name, cfg)
            vector = encoder.encode([Image.new("RGB", (224, 224))])
            if vector.ndim != 2 or vector.shape[0] != 1 or not np.isfinite(vector).all():
                raise ValueError("invalid output")
            print(f"{name} OK ({vector.shape[1]} dimensions)")
            del encoder
        except Exception as exc:
            raise SystemExit(f"{name} offline check failed: {exc}") from exc


def warm_default(engine):
    """Run a single inference through the default encoder without touching the gallery."""
    rep = engine.cfg["tasks"]["semantic"]["representation"]
    if rep not in engine.available():
        return ""
    name = "clip" if tag_variant(rep) else rep
    try:
        engine.encoder(name).encode([Image.new("RGB", (224, 224))])
        return f" · {name} warmed"
    except Exception:
        log.warning("Could not warm %s. Check weights and offline settings.", name, exc_info=True)
        return f" · {name} warm-up failed (see server log)"
