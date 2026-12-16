"""Re-ranking in the demo, shown as rank movement: the top k before re-ranking on one strip,
the top k after on another, and a line from each result's old place to its new one.
Pure functions; src/demo.py runs the searches and app/app.py shows the HTML."""
from html import escape
from urllib.parse import quote

from src.evaluate import config_label, parse_config

MOVE_COLORS = {"up": "#2E9E5B", "down": "#D1495B", "same": "#8A94A6", "new": "#D9822B"}
DROPPED = "#6B7590"


def base_label(label: str) -> str | None:
    """The configuration without its re-rankers ('fusion@hnsw+aqe' -> 'fusion@hnsw'), or None
    when `label` re-ranks nothing."""
    rep, index, rerank = parse_config(label)
    return config_label(rep, index) if rerank else None


def rank_moves(before: list[int], after: list[int], k: int) -> list[dict]:
    """For each result after re-ranking: {id, rank, was, move}. `before` is the ranking without
    re-ranking, usually deeper than k; `was` is the rank there (None if not found). move: up /
    down / same, or new when it was not in the top k before."""
    pos = {i: r + 1 for r, i in enumerate(before)}
    out = []
    for r, i in enumerate(after, start=1):
        was = pos.get(i)
        if was is None or was > k:
            move = "new"
        else:
            move = "up" if was > r else "down" if was < r else "same"
        out.append({"id": i, "rank": r, "was": was, "move": move})
    return out


def move_summary(moves: list[dict]) -> str:
    n = {m: sum(x["move"] == m for x in moves) for m in ("new", "up", "down", "same")}
    return f"{n['new']} new · {n['up']} up · {n['down']} down · {n['same']} unchanged"


def file_url(path) -> str:
    """URL of a local file through Gradio's file route (the folder must be in allowed_paths)."""
    return "/gradio_api/file=" + quote(str(path).replace("\\", "/"), safe="/:")


def _cell(item: dict, badge: str, color: str, faded: bool = False, title: str = "") -> str:
    fade = 0.35 if faded else 1
    return (f'<div title="{escape(title)}" style="position:relative;opacity:{fade}">'
            f'<img src="{escape(file_url(item["path"]))}" alt="result {item["id"]}" '
            f'style="width:100%;aspect-ratio:1/1;object-fit:cover;border-radius:6px;'
            f'display:block;border:3px solid {color}">'
            f'<span style="position:absolute;left:5px;top:5px;background:{color};color:#fff;'
            f'font:600 11px/1.5 sans-serif;padding:0 5px;border-radius:4px;'
            f'white-space:nowrap">{escape(badge)}</span></div>')


def _strip(cells: list[str], k: int) -> str:
    return (f'<div style="display:grid;grid-template-columns:repeat({k},1fr);gap:6px">'
            + "".join(cells) + "</div>")


def _after_title(m: dict) -> str:
    if m["move"] == "new":
        was = f"was #{m['was']}" if m["was"] else "was not in the ranking before"
        return f"new in the top results ({was})"
    return {"up": f"moved up from #{m['was']}", "down": f"moved down from #{m['was']}",
            "same": "same place"}[m["move"]]


def _after_badge(item: dict, m: dict) -> str:
    mark = item.get("mark", "")
    if m["move"] == "new":
        return f"{mark}#{m['rank']} ←#{m['was']}" if m["was"] else f"{mark}#{m['rank']} new"
    arrow = {"up": f"▲{(m['was'] or 0) - m['rank']}", "down": f"▼{m['rank'] - (m['was'] or 0)}",
             "same": "="}[m["move"]]
    return f"{mark}#{m['rank']} {arrow}"


def rank_flow_html(before: list[dict], after: list[dict], moves: list[dict], base: str,
                   label: str) -> str:
    """Two thumbnail strips (before / after re-ranking) joined by a line per result that was in
    both top k. before / after: [{id, path, mark}], top k; moves: rank_moves for `after`."""
    k = max(len(before), len(after), 1)
    kept = {m["id"] for m in moves if m["move"] != "new"}
    top = [_cell(it, f"{it.get('mark', '')}#{r}" + ("" if it["id"] in kept else " · out"),
                 MOVE_COLORS["same"] if it["id"] in kept else DROPPED,
                 faded=it["id"] not in kept)
           for r, it in enumerate(before, start=1)]
    bottom = [_cell(it, _after_badge(it, m), MOVE_COLORS[m["move"]], title=_after_title(m))
              for it, m in zip(after, moves)]
    lines = "".join(
        f'<line x1="{(m["was"] - 0.5) * 100:.0f}" y1="0" x2="{(m["rank"] - 0.5) * 100:.0f}" '
        f'y2="60" stroke="{MOVE_COLORS[m["move"]]}" stroke-width="3" '
        f'vector-effect="non-scaling-stroke"/>'
        for m in moves if m["move"] != "new")
    label_style = "font:600 13px/1.6 sans-serif;margin:2px 0"
    legend = " · ".join(f'<span style="color:{c}">■ {name}</span>' for name, c in
                        (("moved up", MOVE_COLORS["up"]), ("moved down", MOVE_COLORS["down"]),
                         ("same place", MOVE_COLORS["same"]),
                         ("new in the top k", MOVE_COLORS["new"])))
    return (f'<div style="margin:4px 0 8px">'
            f'<div style="{label_style}">Before re-ranking: {escape(base)}</div>'
            + _strip(top, k)
            + f'<svg viewBox="0 0 {k * 100} 60" preserveAspectRatio="none" '
              f'style="width:100%;height:56px;display:block">{lines}</svg>'
            + _strip(bottom, k)
            + f'<div style="{label_style}">After: {escape(label)} &nbsp; '
              f'<span style="font-weight:400">{legend}</span></div></div>')
