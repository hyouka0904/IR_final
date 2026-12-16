"""Loopback API for a persistent, single-writer demo backend."""
import base64
import io
import os
import secrets
from dataclasses import asdict
from pathlib import Path

import numpy as np
import requests
from PIL import Image

from src.demo import DemoState, UserGallery, _abs
from src.pipeline import vector_line
from src.preprocess import preprocess
from src.schema import SearchRequest, SearchResponse, SearchResult


def token():
    value = os.environ.get("IR_BACKEND_TOKEN")
    if not value:
        raise ValueError("Set IR_BACKEND_TOKEN in both processes before starting split mode")
    return value


def create_api(state):
    from fastapi import Depends, FastAPI, Header, HTTPException

    expected = "Bearer " + token()

    def authorize(authorization: str = Header(default="")):
        if not secrets.compare_digest(authorization, expected):
            raise HTTPException(401, "Invalid backend token")

    api = FastAPI(dependencies=[Depends(authorize)], docs_url=None, redoc_url=None,
                  openapi_url=None)

    @api.get("/catalog")
    def catalog():
        return {r: state.engine.index_kinds(r) for r in state.engine.available()}

    @api.get("/status")
    def status():
        return state.gallery_status()

    @api.post("/search")
    def search(body: dict):
        try:
            req = SearchRequest(image=_decode(body["image"]), **body["options"])
            with state.lock:
                response = state.engine.search(req)
            return {"response": asdict(response),
                    "paths": {r.image_id: str(path) for r in response.results
                              if (path := state.path_of(r.image_id)) is not None}}
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @api.post("/add")
    def add(body: dict):
        try:
            photo = state.add(_decode(body["image"]))
            return {"id": photo, "path": str(state.path_of(photo))}
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @api.post("/vectors")
    def vectors(rep: str, ids: list[int]):
        with state.lock:
            return state.engine.vectors_of(rep, ids).tolist()

    @api.get("/path/{image_id}")
    def path_of(image_id: int):
        with state.lock:
            path = state.path_of(image_id)
            return str(path) if path else None

    return api


def _encode(image, max_side):
    # Strip EXIF after orientation, preserve pixels without another JPEG round trip.
    out = io.BytesIO()
    preprocess(image, max_side).save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode("ascii")


def _decode(encoded):
    with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as image:
        return image.copy()


class RemoteEngine:
    def __init__(self, cfg, port, client=None):
        self.url = f"http://127.0.0.1:{int(port)}"
        self.max_side = cfg["preprocess"]["max_side"]
        self.paths = {}
        self.options = {"timeout": (5, 600)} if client is None else {}
        self.client = client or requests.Session()
        if client is None:
            self.client.trust_env = False
            self.client.max_redirects = 0
        self.headers = {"Authorization": "Bearer " + token()}
        self.catalog = self.call("/catalog")

    def call(self, route, body=None, **params):
        response = self.client.request("GET" if body is None else "POST", self.url + route,
                                       headers=self.headers, params=params, json=body, **self.options)
        if response.status_code == 422:
            raise ValueError(response.json()["detail"])
        response.raise_for_status()
        return response.json()

    def available(self):
        return list(self.catalog)

    def index_kinds(self, rep):
        return self.catalog[rep]

    def can_rerank(self, rep):
        return vector_line(rep) is not None

    def search(self, req):
        opts = vars(req).copy()
        image = opts.pop("image")
        if req.crop:
            image = preprocess(image, self.max_side, opts.pop("crop"))
        result = self.call("/search", {"image": _encode(image, self.max_side), "options": opts})
        self.paths.update({int(i): Path(path) for i, path in result["paths"].items()})
        data = result["response"]
        data["results"] = [SearchResult(**row) for row in data["results"]]
        data["rerank"] = tuple(data["rerank"])
        return SearchResponse(**data)

    def vectors_of(self, rep, ids):
        return np.asarray(self.call("/vectors", list(ids), rep=rep), dtype=np.float32)


class RemoteState(DemoState):
    """The UI shares the host's read-only asset paths. Only the server changes the gallery."""
    def __init__(self, cfg, port, client=None):
        super().__init__(RemoteEngine(cfg, port, client), cfg, {}, UserGallery(_abs(cfg["user"]["dir"])))

    def add(self, img):
        with self.lock:
            result = self.engine.call("/add", {"image": _encode(img, self.engine.max_side)})
            self._user_files[result["id"]] = Path(result["path"])
            return result["id"]

    def path_of(self, image_id):
        path = self.engine.paths.get(image_id) or super().path_of(image_id)
        if path is None:
            remote = self.engine.call(f"/path/{int(image_id)}")
            if remote:
                path = self.engine.paths[image_id] = Path(remote)
        return path

    def gallery_status(self):
        return self.engine.call("/status")
