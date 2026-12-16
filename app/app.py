"""Web demo (Gradio): query photo -> semantic or similar search, add photos, hard queries, and
a Compare tab that runs several configurations on the same photo side by side.

    python app/app.py                                  # http://127.0.0.1:7860 (demo.host / demo.port)
    python app/app.py --host 0.0.0.0 --auth user:pass  # reachable from the LAN / VPN, with a login
    python app/app.py --share                          # temporary public Gradio link
UI wiring only; the logic lives in src/demo.py and every search goes through SearchEngine.search.
"""
import argparse
import inspect
import os
import shutil
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gradio as gr  # noqa: E402
import gradio.routes  # noqa: E402
from PIL import Image  # noqa: E402

from src.config import load_config, resolve_path  # noqa: E402
from src.demo import (EDIT_TYPES, DemoState, Truth, _abs, add_handler,  # noqa: E402
                      after_upload, apply_demo_edit, compare_choices, compare_search,
                      hard_queries,
                      hard_queries_header, hard_queries_label, load_example, preset_configs,
                      query_image_path, reps_for_task, run_search)

AUTO_RERANK = ["aqe", "mmr"]  # Rocchio runs from the marked results instead

# Light / dark switch: Gradio styles the page dark when <body> has the "dark" class. The choice is
# remembered in the browser; with no choice yet the OS setting decides.
THEME_JS = """
() => {
  let mode = null;
  try { mode = localStorage.getItem('ir-demo-theme'); } catch (e) {}
  if (!mode) mode = window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  document.body.classList.toggle('dark', mode === 'dark');
}
"""
TOGGLE_JS = """
() => {
  const dark = !document.body.classList.contains('dark');
  document.body.classList.toggle('dark', dark);
  try { localStorage.setItem('ir-demo-theme', dark ? 'dark' : 'light'); } catch (e) {}
}
"""


def move_uploads_keeping_cached(files: list[str], destinations: list[str]) -> None:
    """Gradio's move of uploaded files into its cache, minus one Windows race. The cache folder
    is named by the file's content hash, so a file already there has the same bytes; Gradio
    overwrites it anyway (on Windows shutil.move then copies, truncating it first) after the
    upload has returned, so an event that starts at once can read it half-written ("cannot
    identify image file"). The image editor re-uploads its photo on every event, so a second
    search on the same photo, or one on a photo the demo put in the editor, failed."""
    for file, dest in zip(files, destinations, strict=False):
        if os.path.exists(dest):
            os.remove(file)
        else:
            shutil.move(file, dest)


gradio.routes.move_uploaded_files_to_cache = move_uploads_keeping_cached


def editor_image(value) -> Image.Image | None:
    """The (cropped) photo from a gr.ImageEditor value."""
    if value is None:
        return None
    if isinstance(value, dict):
        value = value.get("composite") if value.get("composite") is not None \
            else value.get("background")
    if value is None:
        return None
    return value if isinstance(value, Image.Image) else Image.fromarray(value)


LEGEND = {"semantic": "✓ relevant · ✗ not relevant (shares the query's COCO categories, as in "
                       "the evaluation) · 🏆 most relevant results",
          "similar": "★ target image · 🏆 target ranked highest"}


def compare_tab(state: DemoState) -> None:
    """Several configurations on the same photo, one row of results each (inside a gr.Tab)."""
    cfg = state.cfg
    ccfg = cfg["demo"]["compare"]
    n_rows, k = int(ccfg["max_rows"]), int(ccfg["k"])
    presets = [p["name"] for p in ccfg["presets"]]
    examples = cfg["demo"].get("examples") or []
    start_task, start_labels = (preset_configs(state, presets[0]) if presets
                                else ("semantic", compare_choices(state, "semantic")[:n_rows]))

    truth = gr.State(None)    # Truth for the photo on screen, or None
    source = gr.State(None)   # its gallery id, when it is (an edit of) a gallery image
    pinned = gr.State(None)   # a photo added here: the target of the next uploads
    shown = gr.State(None)    # when this tab last put a photo in the editor (time.time())
    current = gr.State(None)  # that photo: the chained Compare runs on it, because the editor
    # re-uploads a photo the app sets and is not readable until that finishes
    with gr.Row():
        with gr.Column(scale=1, min_width=320):
            query = gr.ImageEditor(type="pil", label="Query photo (crop in the editor)",
                                   format="png", height=360)
            task = gr.Radio(["semantic", "similar"], value=start_task, label="Task")
            configs = gr.Dropdown(compare_choices(state, start_task), value=start_labels,
                                  multiselect=True, max_choices=n_rows,
                                  label=f"Configurations (one row each, up to {n_rows})")
            gr.Markdown("Presets")
            with gr.Row():
                preset_btns = [gr.Button(name, size="sm") for name in presets]
            run_btn = gr.Button("Compare", variant="primary")
            if examples:
                gr.Markdown("Examples (load and compare)")
                with gr.Row():
                    example_btns = [gr.Button(ex["label"], size="sm") for ex in examples]
            else:
                example_btns = []
            gr.Markdown("Edit the photo as the similar-task queries are edited")
            with gr.Row():
                edit_btns = [gr.Button(e, size="sm") for e in EDIT_TYPES]
            with gr.Row():
                add_btn = gr.Button("Add to gallery as the target", size="sm")
                clear_btn = gr.Button("Clear target", size="sm")
            msg = gr.Markdown()
        with gr.Column(scale=3):
            info = gr.Markdown()
            slots = []
            for _ in range(n_rows):
                with gr.Group(visible=False) as group:
                    header = gr.Markdown()
                    gallery = gr.Gallery(show_label=False, columns=k, rows=1, height=190,
                                         object_fit="cover", allow_preview=True)
                slots.append((group, header, gallery))
    slot_outputs = [c for slot in slots for c in slot]

    def info_text(t):
        if t is None:
            return "No known answer for this photo: pick an example, or add a photo as the target."
        return f"**Query:** {t.note}  \n{LEGEND[t.kind]}"

    def run(value, task_v, labels, t):
        return run_on(editor_image(value), task_v, labels, t)

    def run_on(img, task_v, labels, t):
        if img is None:
            return ["Upload a photo or pick an example first."] + \
                [gr.update(visible=False), "", []] * n_rows
        rows = compare_search(state, img, task_v, list(labels or [])[:n_rows], k, t)
        out = [info_text(t)]
        for i in range(n_rows):
            if i < len(rows):
                out += [gr.update(visible=True), rows[i]["header"], rows[i]["items"]]
            else:
                out += [gr.update(visible=False), "", []]
        return out

    def keep_runnable(task_v, labels):
        choices = compare_choices(state, task_v)
        kept = [c for c in (labels or []) if c in choices]
        if not kept:
            name = next((p["name"] for p in ccfg["presets"] if p["task"] == task_v), None)
            kept = preset_configs(state, name)[1] if name else choices[:n_rows]
        return gr.update(choices=choices, value=kept)

    def on_preset(name):
        task_v, labels = preset_configs(state, name)
        return task_v, gr.update(choices=compare_choices(state, task_v), value=labels)

    def on_example(i, labels):
        ex = examples[i]
        try:
            img, t, task_v, src = load_example(state, ex)
        except (KeyError, OSError, ValueError) as e:
            return (gr.update(), None, gr.update(), gr.update(), gr.update(), gr.update(), None,
                    gr.update(), f"⚠ could not load example {ex['label']!r}: {e}")
        if ex.get("preset"):
            conf = gr.update(choices=compare_choices(state, task_v),
                             value=preset_configs(state, ex["preset"])[1])
        else:
            conf = keep_runnable(task_v, labels)
        return img, img, t, src, task_v, conf, None, time.time(), ""

    def on_edit(edit, cur, value, src, task_v, labels):
        img, t, text = apply_demo_edit(state, cur if cur is not None else editor_image(value),
                                       edit, src)
        if img is None:
            return gr.update(), None, None, gr.update(), gr.update(), gr.update(), text
        return img, img, t, "similar", keep_runnable("similar", labels if task_v == "similar"
                                                     else []), time.time(), text

    def on_upload(set_at, t, src, pin, cur):
        now = time.time()
        echo = set_at is not None and now - set_at < cfg["demo"]["upload_echo_s"]
        t, src = after_upload(now, set_at, cfg["demo"]["upload_echo_s"], t, src, pin)
        return t, src, cur if echo else None  # a new photo: edits read the editor instead

    def on_add(value):
        img = editor_image(value)
        if img is None:
            return gr.update(), gr.update(), gr.update(), "Upload a photo first."
        try:
            new_id = state.add(img)
        except Exception as e:  # nothing was added; say why
            return gr.update(), gr.update(), gr.update(), \
                f"⚠ could not add the photo ({type(e).__name__}): {e}"
        t = Truth("similar", targets=(new_id,), note=f"target = the photo added as #{new_id}")
        return t, new_id, new_id, (f"Added as #{new_id}. Upload another photo of the same "
                                   f"scene, or use an edit button, then Compare.")

    outputs = [info] + slot_outputs
    run_btn.click(run, [query, task, configs, truth], outputs)
    run_io = dict(fn=run_on, inputs=[current, task, configs, truth], outputs=outputs)
    task.input(keep_runnable, [task, configs], configs)
    for btn, name in zip(preset_btns, presets):
        btn.click(lambda n=name: on_preset(n), None, [task, configs]).then(
            run, [query, task, configs, truth], outputs)
    for i, btn in enumerate(example_btns):
        btn.click(lambda labels, i=i: on_example(i, labels), configs,
                  [query, current, truth, source, task, configs, pinned, shown, msg]
                  ).then(**run_io)
    for btn, edit in zip(edit_btns, EDIT_TYPES):
        btn.click(lambda c, v, s, tv, lb, e=edit: on_edit(e, c, v, s, tv, lb),
                  [current, query, source, task, configs],
                  [query, current, truth, task, configs, shown, msg]
                  ).then(**run_io)
    query.upload(on_upload, [shown, truth, source, pinned, current], [truth, source, current])
    add_btn.click(on_add, query, [truth, source, pinned, msg])
    clear_btn.click(lambda: (None, None, None, "Target cleared."), None,
                    [truth, source, pinned, msg])


def _js_on_launch() -> bool:
    """Gradio 6 takes js on launch(); Gradio 5 only on gr.Blocks (which warns that it moves)."""
    return "js" in inspect.signature(gr.Blocks.launch).parameters


def build_app(state: DemoState) -> gr.Blocks:
    cfg = state.cfg
    engine = state.engine
    available = engine.available()
    sem_reps = reps_for_task(cfg, available, "semantic")
    sem_default = cfg["tasks"]["semantic"]["representation"]
    sem_default = sem_default if sem_default in sem_reps else (sem_reps or [None])[0]

    def index_update(rep, value="flat"):
        kinds = engine.index_kinds(rep) if rep else ["flat"]
        return gr.update(choices=kinds, value=value if value in kinds else "flat")

    def rerank_update(rep):
        ok = bool(rep) and engine.can_rerank(rep)
        return gr.update(interactive=True) if ok else gr.update(interactive=False, value=[])

    def on_task(task):
        reps = reps_for_task(cfg, available, task)
        default = cfg["tasks"][task]["representation"]
        rep = default if default in reps else (reps or [None])[0]
        return gr.update(choices=reps, value=rep), index_update(rep), rerank_update(rep)

    def on_rep(task, rep):
        return (gr.update(value=hard_queries(cfg, rep) if rep else [],
                          headers=hard_queries_header(cfg, rep or "-"),
                          label=hard_queries_label(task, rep or "-", cfg)),
                index_update(rep), rerank_update(rep))

    def search(value, task, rep, index, rerank, k, qid):
        items, tags, timings, choices = run_search(state, editor_image(value), task, rep, k,
                                                   index, rerank, query_qid=qid)
        marks = gr.update(choices=choices, value=[])
        return items, tags, timings, marks, gr.update(choices=choices, value=[])

    def rocchio(value, task, rep, index, rerank, k, qid, rel, nonrel):
        if not rel and not nonrel:
            return gr.update(), gr.update(), "⚠ Mark at least one result as relevant or not relevant."
        if not engine.can_rerank(rep):
            return gr.update(), gr.update(), (f"⚠ Rocchio needs a vector representation; "
                                              f"{rep} has none.")
        items, tags, timings, _ = run_search(state, editor_image(value), task, rep, k, index,
                                             list(rerank or []) + ["rocchio"],
                                             feedback=(list(rel), list(nonrel)), query_qid=qid)
        return items, tags, timings

    def on_add(value):
        return add_handler(state, editor_image(value))

    def on_hard(evt: gr.SelectData):
        row = evt.row_value if getattr(evt, "row_value", None) else None
        if not row:
            return gr.update(), gr.update(), gr.update()
        qid = int(row[0])
        return Image.open(query_image_path(cfg, qid)).convert("RGB"), qid, time.time()

    def on_upload(set_at, current):
        """Gradio reports an upload also when on_hard fills the editor: keep that query."""
        return after_upload(time.time(), set_at, cfg["demo"]["upload_echo_s"], current,
                            None, None)[0]

    blocks_kw = {"title": "Zero-shot image search"}
    if not _js_on_launch():
        blocks_kw["js"] = THEME_JS
    with warnings.catch_warnings():  # Gradio 5: "js ... will be removed in Gradio 6.0" (handled)
        warnings.filterwarnings("ignore", message=".*'js' parameter.*", category=DeprecationWarning)
        demo = gr.Blocks(**blocks_kw)
    with demo:
        with gr.Row():
            gr.Markdown("## Zero-shot image-to-image search")
            theme_btn = gr.Button("🌓 Light / dark", size="sm", scale=0, min_width=140)
        with gr.Tabs():
            with gr.Tab("Compare"):
                compare_tab(state)
            with gr.Tab("Search"):
                qid = gr.State(None)  # the evaluation query on screen, if loaded from the panel
                shown = gr.State(None)  # when on_hard put it in the editor
                with gr.Row():
                    with gr.Column(scale=1):
                        query = gr.ImageEditor(type="pil", format="png",
                                               label="Query photo (crop in the editor)")
                        task = gr.Radio(["semantic", "similar"], value="semantic", label="Task")
                        rep = gr.Dropdown(sem_reps, value=sem_default, label="Representation")
                        with gr.Row():
                            index = gr.Dropdown(engine.index_kinds(sem_default) if sem_default else ["flat"],
                                                value="flat", label="Index")
                            rerank = gr.CheckboxGroup(AUTO_RERANK, value=[], label="Re-rank",
                                                      interactive=bool(sem_default)
                                                      and engine.can_rerank(sem_default))
                        k = gr.Slider(1, 50, value=cfg["search"]["k"], step=1, label="k")
                        search_btn = gr.Button("Search", variant="primary")
                        qtags = gr.Textbox(label="Query tags", interactive=False)
                        add_btn = gr.Button("Add this photo to the gallery")
                        add_msg = gr.Markdown()
                    with gr.Column(scale=2):
                        results = gr.Gallery(label="Results (#rank · score · shared tags)", columns=5,
                                             height="auto")
                        timings = gr.Markdown()
                        with gr.Accordion("Rocchio feedback: mark results, then re-run", open=False):
                            with gr.Row():
                                rel = gr.CheckboxGroup([], label="Relevant")
                                nonrel = gr.CheckboxGroup([], label="Not relevant")
                            rocchio_btn = gr.Button("Re-run with feedback")
                        hard = gr.Dataframe(value=hard_queries(cfg, sem_default) if sem_default else [],
                                            headers=hard_queries_header(cfg, sem_default or "-"),
                                            interactive=False,
                                            label=hard_queries_label("semantic", sem_default or "-", cfg))
                theme_btn.click(None, None, None, js=TOGGLE_JS)
                task.change(on_task, task, [rep, index, rerank])
                rep.change(on_rep, [task, rep], [hard, index, rerank])
                query.upload(on_upload, [shown, qid], qid)  # a new photo is not one
                search_btn.click(search, [query, task, rep, index, rerank, k, qid],
                                 [results, qtags, timings, rel, nonrel])
                rocchio_btn.click(rocchio, [query, task, rep, index, rerank, k, qid, rel, nonrel],
                                  [results, qtags, timings])
                add_btn.click(on_add, query, add_msg)
                hard.select(on_hard, None, [query, qid, shown])
    return demo


def launch_kwargs(cfg: dict, host: str | None = None, port: int | None = None,
                  auth: str | None = None, share: bool = False) -> dict:
    """Gradio serves only files under allowed_paths (plus cwd/temp): allow the gallery, Holidays
    and the user photos wherever they live, so the demo works from any working directory."""
    kw = {"server_name": host or cfg["demo"]["host"], "server_port": port or cfg["demo"]["port"],
          "allowed_paths": [str(resolve_path(cfg, "data")), str(_abs(cfg["user"]["dir"])),
                            str(resolve_path(cfg, "holidays"))],
          "share": share}
    if auth:
        user, sep, password = auth.partition(":")
        if not sep or not user:
            raise SystemExit("--auth must look like user:password")
        kw["auth"] = (user, password)
    if _js_on_launch():
        kw["js"] = THEME_JS
    return kw


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--host", help=f"default demo.host ({cfg['demo']['host']}); 0.0.0.0 = every "
                                   "network interface (LAN / VPN)")
    ap.add_argument("--port", type=int, help=f"default demo.port ({cfg['demo']['port']})")
    ap.add_argument("--auth", default=os.environ.get("IR_DEMO_AUTH"),
                    help="user:password login (or the IR_DEMO_AUTH environment variable); "
                         "set it whenever the demo is reachable from other machines")
    ap.add_argument("--share", action="store_true", help="also create a public Gradio link")
    args = ap.parse_args()
    state = DemoState.create(cfg)
    print(f"gallery loaded; available: {', '.join(state.engine.available())}; "
          f"user photos: {len(state.user.records()) - len(state.skipped)}"
          + (f"; skipped unreadable user photos: {state.skipped}" if state.skipped else ""))
    if not state.engine.available():
        print("!! nothing to search yet: run scripts/01_download.py, 02_embed.py, 03_tag.py and "
              "04_build_index.py first")
    kw = launch_kwargs(cfg, args.host, args.port, args.auth, args.share)
    if kw["server_name"] == "0.0.0.0":
        print(f"listening on every interface: open http://127.0.0.1:{kw['server_port']} here, or "
              f"http://<this machine's IP>:{kw['server_port']} from another machine")
    build_app(state).launch(**kw)


if __name__ == "__main__":
    main()
