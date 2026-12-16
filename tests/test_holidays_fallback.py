"""INRIA Holidays over HTTPS from Kaggle when the FTP sources fail (some networks block FTP)."""
import functools
import http.server
import io
import json
import runpy
import threading
import zipfile
from pathlib import Path

import pytest

from src import download
from tests.test_download import _Handler, _jpeg

KAGGLE_RPC = "/v1/datasets.DatasetApiService/DownloadDataset"
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


class _KaggleHandler(_Handler):
    """Kaggle's download RPC (POST, answers 302 to a signed storage URL) plus plain files."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.posts.append((self.path, body))
        if self.path != KAGGLE_RPC or body != {"ownerSlug": "owner", "datasetSlug": "holidays"}:
            self.send_error(404)
            return
        self.send_response(302)
        self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/bundle.zip")
        self.send_header("Content-Length", "0")
        self.end_headers()


@pytest.fixture
def kaggle(tmp_path):
    root = tmp_path / "kaggle_srv"
    root.mkdir()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _KaggleHandler)
    srv.root, srv.posts = root, []
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    yield srv, root, f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def _bundle(path: Path, names) -> None:
    """The Kaggle layout: images/<name>.jpg plus groundtruth.json."""
    with zipfile.ZipFile(path, "w") as z:
        for n in names:
            z.writestr(f"images/{n}.jpg", _jpeg())
        z.writestr("groundtruth.json", "{}")


def test_kaggle_download_url_returns_the_signed_location_without_following_it(kaggle):
    srv, root, base = kaggle
    url = download.kaggle_download_url("owner/holidays", api=base)
    assert url == f"{base}/bundle.zip"
    assert srv.posts == [(KAGGLE_RPC, {"ownerSlug": "owner", "datasetSlug": "holidays"})]


def test_extract_jpgs_reads_a_zip_flat(tmp_path):
    _bundle(tmp_path / "b.zip", ["100000", "100001"])
    assert download.extract_jpgs(tmp_path / "b.zip", tmp_path / "out") == 2
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["100000.jpg", "100001.jpg"]


def _holidays_cfg(tmp_path, base, n_images):
    return {"paths": {"holidays": str(tmp_path / "holidays")},
            "integrity": {"holidays": {"images": n_images}},
            "sources": {"holidays": [f"{base}/missing1.tar.gz", f"{base}/missing2.tar.gz"],
                        "holidays_kaggle": "owner/holidays", "kaggle_api": base}}


def _holidays_step(monkeypatch):
    """holidays() from scripts/01_download.py (scripts import _bootstrap from their own folder)."""
    monkeypatch.syspath_prepend(str(SCRIPTS))
    return runpy.run_path(str(SCRIPTS / "01_download.py"), run_name="not_main")["holidays"]


def test_holidays_falls_back_to_kaggle_when_ftp_sources_fail(kaggle, tmp_path, monkeypatch):
    srv, root, base = kaggle
    names = ["100000", "100001", "100100"]
    _bundle(root / "bundle.zip", names)
    cfg = _holidays_cfg(tmp_path, base, len(names))
    stale = tmp_path / "holidays" / "missing1.tar.gz.part"  # left by a blocked FTP transfer
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"")
    holidays = _holidays_step(monkeypatch)
    assert holidays(cfg, check_only=False) is True
    jpg = tmp_path / "holidays" / "jpg"
    assert sorted(p.stem for p in jpg.glob("*.jpg")) == names
    assert not stale.exists()


def test_holidays_without_kaggle_fallback_still_reports_failure(kaggle, tmp_path, monkeypatch):
    _, _, base = kaggle
    cfg = _holidays_cfg(tmp_path, base, 3)
    del cfg["sources"]["holidays_kaggle"]
    holidays = _holidays_step(monkeypatch)
    assert holidays(cfg, check_only=False) is False
