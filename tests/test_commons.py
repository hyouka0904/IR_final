"""src/commons.py: the Wikimedia Commons client (file records from canned API pages)."""
import pytest

from src import commons


class FakeResponse:
    status_code = 200
    headers: dict = {}

    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


def _page(title, w=1600, h=1200):
    return {"title": title, "imageinfo": [{
        "width": w, "height": h, "mime": "image/jpeg", "thumburl": f"https://t/{title}",
        "descriptionurl": f"https://d/{title}",
        "extmetadata": {"Artist": {"value": "<b>Jane</b> Doe"},
                        "LicenseShortName": {"value": "CC BY 4.0"}}}]}


def test_file_infos_builds_records_from_api_pages(monkeypatch):
    seen = []

    def fake_get(url, params=None, headers=None, timeout=None):
        seen.append(params)
        return FakeResponse({"query": {"pages": {"1": _page("File:b c.jpg"),
                                                  "2": _page("File:a.jpg")}}})
    monkeypatch.setattr(commons.requests, "get", fake_get)
    monkeypatch.setattr(commons.time, "sleep", lambda s: None)
    got = commons.file_infos(["File:a.jpg", "File:b_c.jpg"], "https://api", 960)
    assert [p["title"] for p in got] == ["File:a.jpg", "File:b c.jpg"]  # asked-for order
    assert got[0] == {"title": "File:a.jpg", "url": "https://t/File:a.jpg",
                      "source": "https://d/File:a.jpg", "author": "Jane Doe",
                      "license": "CC BY 4.0"}
    assert seen[0]["iiurlwidth"] == 960 and seen[0]["titles"] == "File:a.jpg|File:b c.jpg"


def test_file_infos_names_missing_titles(monkeypatch):
    monkeypatch.setattr(commons.requests, "get",
                        lambda *a, **k: FakeResponse({"query": {"pages": {"1": _page("File:a.jpg")}}}))
    monkeypatch.setattr(commons.time, "sleep", lambda s: None)
    with pytest.raises(ValueError, match="File:nope.jpg"):
        commons.file_infos(["File:a.jpg", "File:nope.jpg"], "https://api", 960)


def test_plain_text_strips_markup():
    assert commons.plain_text("<a href='x'>Jane&nbsp;Doe</a>\n  (talk)") == "Jane Doe (talk)"


def test_category_follows_continuation(monkeypatch):
    seen = []

    def get(url, params, **kwargs):
        seen.append(params.copy())
        data = {"query": {"pages": {"1": _page(str(len(seen)))}}}
        if len(seen) == 1:
            data["continue"] = {"gcmcontinue": "next"}
        return FakeResponse(data)

    monkeypatch.setattr(commons.requests, "get", get)
    pages = commons.category_files("local", "Category:Test", 640)
    assert [p["title"] for p in pages] == ["1", "2"]
    assert "gcmcontinue" not in seen[0] and seen[1]["gcmcontinue"] == "next"


def test_rate_limit_honors_retry_after(monkeypatch):
    waits = []
    limited = FakeResponse({})
    limited.status_code = 429
    limited.headers = {"Retry-After": "7"}
    success = FakeResponse({})
    responses = iter([limited, success])
    monkeypatch.setattr(commons.requests, "get", lambda *a, **kw: next(responses))
    monkeypatch.setattr(commons.time, "sleep", waits.append)
    assert commons.get_politely("local") is success
    assert waits == [1, 7, 1]
