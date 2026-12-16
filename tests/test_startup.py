import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.config import load_config
from src.demo import DemoState, UserGallery, compare_choices, run_search
from src.pipeline import SearchEngine
from src.schema import SearchRequest
from src.service import RemoteState, create_api
from src.startup import gallery_files, warm_default
from tests.fakes import COLORS, solid, tag_engine


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    cfg = load_config()
    cfg["user"]["dir"] = str(tmp_path / "user")
    for key in ("data", "cache", "holidays"):
        cfg["paths"][key] = str(tmp_path / key)
    monkeypatch.setenv("IR_BACKEND_TOKEN", "test-only")
    return cfg


def test_metadata_cache_invalidation(cfg, tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    path = root / "gallery.json"
    path.write_text(json.dumps([dict(image_id=5, file_name="a.jpg")]))
    assert gallery_files(cfg) == {5: root / "train2017/a.jpg"}
    cache = tmp_path / "cache/demo/locations-v1.json"
    old = cache.stat().st_mtime_ns
    assert gallery_files(cfg)[5].name == "a.jpg"
    assert cache.stat().st_mtime_ns == old
    path.write_text(json.dumps([dict(image_id=9, file_name="b.jpg", source="holidays")]))
    assert gallery_files(cfg) == {9: tmp_path / "holidays/jpg/b.jpg"}
    cache.write_bytes(b"bad")
    assert set(gallery_files(cfg)) == {9}


def test_lazy_tags_and_warmup(cfg, tmp_path, monkeypatch):
    base = tag_engine(cfg)
    cfg["tags"].update(base.taggers["tags"].settings())
    cache = tmp_path / "cache"
    base.indexes["clip"].save(cache / "clip/flat")
    base.taggers["tags"].save(cache / "tags")
    base.tag_indexes["tags"].save(cache / "tags")
    monkeypatch.setattr("src.pipeline.get_encoder", lambda name, cfg: base.encoder(name))
    state = DemoState.create(cfg, background=True)
    assert "clip warmed" in state.gallery_status()
    assert base.encoder("clip").calls == 1
    engine = state.engine
    assert "fusion" in engine.available() and not engine.tag_indexes
    image = solid((120, 30, 100))
    photo = state.add(image)
    assert not engine.taggers
    assert photo in engine.gallery_ids("fusion")
    assert engine.tag_indexes["tags"].N == 5
    assert engine.search(SearchRequest(image, "semantic")).results
    assert engine.tag_indexes["tags"].N == 5


def test_warm_failure_is_nonfatal(cfg, monkeypatch):
    engine = tag_engine(cfg)
    monkeypatch.setattr(engine, "encoder", lambda name: None)
    assert "failed" in warm_default(engine)
    assert not warm_default(SearchEngine(cfg, {}, {}))


def test_batched_replay_matches_single_adds(cfg, monkeypatch):
    state = DemoState.create(cfg, tag_engine(cfg))
    for i in range(66):
        state.add(solid((i, 12, 120)))
    engine = tag_engine(cfg)
    flat = engine.indexes["clip"]
    calls = []
    add = flat.add

    def record(x, ids):
        calls.append(len(ids))
        add(x, ids)

    monkeypatch.setattr(flat, "add", record)
    restored = DemoState.create(cfg, engine)
    assert not restored.skipped and calls == [64, 2]
    assert all(e.calls == 0 for e in engine.encoders.values())
    for i in range(50):
        req = SearchRequest(solid((i * 5, 23, 100)), "semantic", 10,
                            ["clip", "tags", "fusion"][i % 3])
        assert engine.search(req).results == state.engine.search(req).results


def test_ui_reconnect_preserves_backend(cfg, tmp_path):
    engine = tag_engine(cfg)
    state = DemoState(engine, cfg, {i: tmp_path / f"{i}.jpg" for i in COLORS},
                      UserGallery(Path(cfg["user"]["dir"])))
    with TestClient(create_api(state)) as http:
        assert http.get("/catalog").status_code == 401
        client = RemoteState(cfg, 7861, http)
        assert compare_choices(client, "semantic") == compare_choices(state, "semantic")
        assert client.path_of(1) == state.path_of(1)
        assert client.path_of(40) is None
        img = solid((121, 56, 186))
        uid = client.add(img)
        assert client.path_of(uid).exists()
        other = RemoteState(cfg, 7861, http)
        assert "1 user photos" in other.gallery_status()
        assert other.path_of(uid) == state.path_of(uid)
        req = SearchRequest(img, "semantic", 5, "fusion", crop=(0, 0, 16, 16),
                            rerank=("rocchio",), feedback=([1], [2]))
        assert other.engine.search(req).results == engine.search(req).results
        assert run_search(other, img, "similar", "clip", 2)[0][0][0] == str(state.path_of(uid))
        np.testing.assert_equal(other.engine.vectors_of("clip", [uid]), engine.vectors_of("clip", [uid]))
        with pytest.raises(ValueError):
            other.engine.search(SearchRequest(img, "semantic", representation="invalid"))


def test_missing_backend_token(cfg, monkeypatch):
    monkeypatch.delenv("IR_BACKEND_TOKEN")
    with pytest.raises(ValueError, match="IR_BACKEND_TOKEN"):
        create_api(None)


def test_offline_check_and_server_options(cfg, monkeypatch):
    import sys
    import os
    import uvicorn
    from app import backend
    from tests.fakes import MeanColorEncoder
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setattr("src.config.load_config", lambda: cfg)
    monkeypatch.setattr(sys, "argv", ["backend", "--check-weights"])
    seen = []

    def encoder(name, cfg):
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        seen.append(name)
        return MeanColorEncoder()

    monkeypatch.setattr("src.encoders.get_encoder", encoder)
    backend.main()
    assert seen == ["clip", "siglip", "dinov2"]
    monkeypatch.setattr("src.encoders.get_encoder", lambda *args: None)
    with pytest.raises(SystemExit, match="offline check failed"):
        backend.main()
    opts = {}
    monkeypatch.setattr(sys, "argv", ["backend", "--no-warmup", "--port", "8761"])
    monkeypatch.setattr(uvicorn, "run", lambda api, **kw: opts.update(kw))
    backend.main()
    assert not cfg["demo"]["warmup"]
    assert opts == dict(host="127.0.0.1", port=8761, workers=1)


def test_sparse_only_catalog_defers_postings_and_restores(cfg, tmp_path, monkeypatch):
    cfg["tasks"]["semantic"]["representation"] = "tags"
    base = tag_engine(cfg, dense=())
    cfg["tags"].update(base.taggers["tags"].settings())
    directory = tmp_path / "cache/tags"
    base.taggers["tags"].save(directory)
    base.tag_indexes["tags"].save(directory)
    monkeypatch.setattr("src.pipeline.get_encoder", lambda name, cfg: base.encoder(name))
    state = DemoState.create(cfg, background=True)
    assert "clip warmed" in state.gallery_status()
    assert state.engine.available() == ["tags"] and not state.engine.taggers
    uid = state.add(solid(COLORS[1]))
    cfg["demo"]["warmup"] = False
    restored = DemoState.create(cfg, background=True)
    assert "1 user photos" in restored.gallery_status()
    assert uid in restored.engine.gallery_ids("tags")
    assert not restored.engine.encoders
