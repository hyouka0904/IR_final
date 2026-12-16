"""Web demo (Gradio): query photo -> semantic or similar search, add photos, hard queries, and
a Compare tab that runs several configurations on the same photo side by side.

    python app/app.py                                  # http://127.0.0.1:7860 (demo.host / demo.port)
    python app/app.py --host 0.0.0.0 --auth user:pass  # reachable from the LAN / VPN, with a login
    python app/app.py --share                          # temporary public Gradio link
UI wiring only; the logic lives in src/demo.py and every search goes through SearchEngine.search.
"""
import argparse
import html
import inspect
import os
import shutil
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Hugging Face reads its offline flag on import, including indirect Gradio imports.
if __name__ == "__main__" and "--offline" in sys.argv:
    os.environ["HF_HUB_OFFLINE"] = "1"

import gradio as gr  # noqa: E402
import gradio.routes  # noqa: E402
from PIL import Image  # noqa: E402

from src.config import load_config, resolve_path  # noqa: E402
from src.evaluate import config_label  # noqa: E402
from src.schema import RERANKERS  # noqa: E402
from src.demo import (EDIT_TYPES, DemoState, _abs, add_handler,  # noqa: E402
                      add_photos, after_upload, apply_demo_edit, compare_both, compare_choices,
                      compare_search, example_groups, hard_queries, query_truth, user_photos,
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
FLOW_NOTE = ("Re-ranked rows show the top results before re-ranking (top strip) and after "
             "(bottom strip); each line joins a photo's old place to its new one. Rocchio rows "
             "use the known answer to judge the top results as feedback, then show the re-run "
             "ranking (the evaluation keeps the judged top results frozen instead).")
TASKS = ("semantic", "similar")


def compare_tab(state: DemoState) -> None:
    """Several configurations on the same photo, one row of results each (inside a gr.Tab).
    One Compare runs the semantic and the similar configurations; `view` picks which to show."""
    cfg = state.cfg
    ccfg = cfg["demo"]["compare"]
    n_rows, k = int(ccfg["max_rows"]), int(ccfg["k"])
    presets = ccfg["presets"]
    groups = example_groups(cfg)  # the examples, one group per feature they show
    examples = [ex for g in groups for ex in g["examples"]]
    echo_s = cfg["demo"]["upload_echo_s"]

    def first_preset(task_v):
        name = next((p["name"] for p in presets if p["task"] == task_v), None)
        return preset_configs(state, name)[1] if name else compare_choices(state, task_v)[:n_rows]

    truth = gr.State(None)    # Truth for the photo on screen, or None
    source = gr.State(None)   # its gallery id, when it is (an edit of) a gallery image
    pinned = gr.State(None)   # photos added here: the targets of the next uploads
    shown = gr.State(None)    # when this tab last put a photo in the editor (time.time())
    current = gr.State(None)  # that photo: the chained Compare runs on it, because the editor
    # re-uploads a photo the app sets and is not readable until that finishes
    with gr.Row():
        with gr.Column(scale=1, min_width=320):
            query = gr.ImageEditor(type="pil", label="Query photo (crop in the editor)",
                                   format="png", height=360)
            configs = {t: gr.Dropdown(compare_choices(state, t), value=first_preset(t),
                                      multiselect=True, max_choices=n_rows,
                                      label=f"{t.capitalize()} configurations (one row each)")
                       for t in TASKS}
            run_btn = gr.Button("Compare (both tasks)", variant="primary")
            gr.Markdown("Presets")
            with gr.Row():
                preset_btns = [gr.Button(p["name"], size="sm") for p in presets]
            example_btns = []
            if groups:
                gr.Markdown("### Examples by feature\nEach button loads a photo with a known "
                            "answer and compares at once.")
            for g in groups:
                with gr.Column(variant="panel"):
                    gr.Markdown(f"**{g['feature']}**" + (f"  \n{g['note']}" if g["note"] else ""))
                    with gr.Row():
                        example_btns += [gr.Button(ex["label"], size="sm")
                                         for ex in g["examples"]]
            gr.Markdown("Edit the photo as the similar-task queries are edited")
            with gr.Row():
                edit_btns = [gr.Button(e, size="sm") for e in EDIT_TYPES]
            with gr.Row():
                add_btn = gr.Button("Add this photo as the target", size="sm")
                clear_btn = gr.Button("Clear target", size="sm")
            msg = gr.Markdown()
            with gr.Accordion("Add photos to the gallery", open=False):
                files = gr.File(file_count="multiple", file_types=["image"], type="filepath",
                                label="Photos to add (searchable at once; never in the "
                                      "evaluation)")
                add_files_btn = gr.Button("Add to gallery", size="sm")
                added = gr.Gallery(user_photos(state, int(ccfg["user_photos"])),
                                   label="Recently added (#id)", columns=4, height=200)
        with gr.Column(scale=3):
            view = gr.Radio(list(TASKS), value=TASKS[0], label="Show",
                            info="Both tasks are searched at once; this only switches the view.")
            info = gr.Markdown()
            boxes, slots = {}, {}
            for t in TASKS:
                with gr.Column(visible=t == TASKS[0]) as boxes[t]:
                    slots[t] = []
                    for _ in range(n_rows):
                        with gr.Group(visible=False) as group:
                            header = gr.Markdown()
                            gallery = gr.Gallery(show_label=False, columns=k, rows=1,
                                                 height=190, object_fit="cover",
                                                 allow_preview=True)
                            flow = gr.HTML(visible=False)
                        slots[t].append((group, header, gallery, flow))
    slot_outputs = [c for t in TASKS for slot in slots[t] for c in slot]

    def info_text(t, view_v):
        if t is None:
            text = "No known answer for this photo: pick an example, or add photos as targets."
        elif t.kind != view_v:
            text = f"**Query:** {t.note} (judged on the {t.kind} rows)"
        else:
            text = f"**Query:** {t.note}  \n{LEGEND[t.kind]}"
        return text + f"  \n{FLOW_NOTE}"

    def fill(rows):
        out = []
        for i in range(n_rows):
            if i >= len(rows):
                out += [gr.update(visible=False), "", gr.update(value=[], visible=True),
                        gr.update(value="", visible=False)]
                continue
            row, f = rows[i], rows[i].get("flow")
            header = row["header"] + (f"  \n{f['summary']}" if f else "")
            out += [gr.update(visible=True), header,
                    gr.update(value=row["items"], visible=f is None),
                    gr.update(value=f["html"] if f else "", visible=f is not None)]
        return out

    def run_on(img, sem, sim, t, view_v):
        if img is None:
            return ["Upload a photo or pick an example first."] + \
                fill([]) * len(TASKS)
        both = compare_both(state, img, list(sem or [])[:n_rows], list(sim or [])[:n_rows], k, t)
        return [info_text(t, view_v)] + fill(both["semantic"]) + fill(both["similar"])

    def run(value, sem, sim, t, view_v):
        return run_on(editor_image(value), sem, sim, t, view_v)

    def show(view_v, t):
        return [info_text(t, view_v)] + [gr.update(visible=view_v == x) for x in TASKS]

    def on_preset(name):
        task_v, labels = preset_configs(state, name)
        return task_v, gr.update(value=labels) if task_v == "semantic" else gr.update(), \
            gr.update(value=labels) if task_v == "similar" else gr.update()

    def on_example(i):
        ex = examples[i]
        try:
            img, t, task_v, src = load_example(state, ex)
        except (KeyError, OSError, ValueError) as e:
            return (gr.update(), None, gr.update(), gr.update(), gr.update(), gr.update(),
                    gr.update(), None, gr.update(), f"⚠ could not load example {ex['label']!r}: {e}")
        conf = {x: gr.update() for x in TASKS}
        if ex.get("preset"):
            conf[task_v] = gr.update(value=preset_configs(state, ex["preset"])[1])
        return (img, img, t, src, task_v, conf["semantic"], conf["similar"], None, time.time(),
                "")

    def on_edit(edit, cur, value, src):
        img, t, text = apply_demo_edit(state, cur if cur is not None else editor_image(value),
                                       edit, src)
        if img is None:
            return gr.update(), None, None, gr.update(), gr.update(), text
        return img, img, t, "similar", time.time(), text

    def on_upload(set_at, t, src, pin, cur):
        now = time.time()
        echo = set_at is not None and now - set_at < echo_s
        t, src = after_upload(now, set_at, echo_s, t, src, pin)
        return t, src, cur if echo else None  # a new photo: edits read the editor instead

    def pin_ids(ids, text):
        if not ids:
            return gr.update(), gr.update(), gr.update(), text, gr.update()
        t = after_upload(0.0, None, 0.0, None, None, tuple(ids))[0]
        return t, None, tuple(ids), text + " Upload another photo of the same scene and " \
            "Compare: the added photos are marked ★.", user_photos(state, int(ccfg["user_photos"]))

    def on_add(value):
        img = editor_image(value)
        if img is None:
            return gr.update(), gr.update(), gr.update(), "Upload a photo first.", gr.update()
        ids, text = add_photos_from_images(img)
        return pin_ids(ids, text)

    def add_photos_from_images(img):
        try:
            return [state.add(img)], "Added this photo."
        except Exception as e:  # nothing was added; say why
            return [], f"⚠ could not add the photo ({type(e).__name__}): {e}"

    outputs = [info] + slot_outputs
    inputs = [query, configs["semantic"], configs["similar"], truth, view]
    run_io = dict(fn=run_on, inputs=[current] + inputs[1:], outputs=outputs)
    run_btn.click(run, inputs, outputs)
    view.change(show, [view, truth], [info] + [boxes[x] for x in TASKS])
    for btn, p in zip(preset_btns, presets):
        btn.click(lambda n=p["name"]: on_preset(n), None,
                  [view, configs["semantic"], configs["similar"]]).then(run, inputs, outputs)
    for i, btn in enumerate(example_btns):
        btn.click(lambda i=i: on_example(i), None,
                  [query, current, truth, source, view, configs["semantic"], configs["similar"],
                   pinned, shown, msg]).then(**run_io)
    for btn, edit in zip(edit_btns, EDIT_TYPES):
        btn.click(lambda c, v, s, e=edit: on_edit(e, c, v, s), [current, query, source],
                  [query, current, truth, view, shown, msg]).then(**run_io)
    query.upload(on_upload, [shown, truth, source, pinned, current], [truth, source, current])
    add_btn.click(on_add, query, [truth, source, pinned, msg, added])
    add_files_btn.click(lambda fs: pin_ids(*add_photos(state, fs)), files,
                        [truth, source, pinned, msg, added]).then(lambda: None, None, files)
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

    def flow_view(img, task, rep, index, rerank, k, qid, feedback=None):
        """The before / after re-ranking chart, or hidden when nothing is re-ranked."""
        if img is None or not rerank:
            return gr.update(value="", visible=False)
        label = config_label(rep, index or "flat", tuple(r for r in RERANKERS if r in rerank))
        row = compare_search(state, img, task, [label], k, query_truth(state, qid), feedback)[0]
        f = row.get("flow")
        if not f:
            return gr.update(value="", visible=False)
        return gr.update(value=f"<p><b>Re-ranking:</b> {html.escape(f['summary'])}</p>"
                         + f["html"], visible=True)

    def search(value, task, rep, index, rerank, k, qid):
        img = editor_image(value)
        items, tags, timings, choices = run_search(state, img, task, rep, k, index, rerank,
                                                   query_qid=qid)
        marks = gr.update(choices=choices, value=[])
        return items, tags, timings, marks, gr.update(choices=choices, value=[]), \
            flow_view(img, task, rep, index, rerank, k, qid)

    def rocchio(value, task, rep, index, rerank, k, qid, rel, nonrel):
        if not rel and not nonrel:
            return gr.update(), gr.update(), \
                "⚠ Mark at least one result as relevant or not relevant.", gr.update()
        if not engine.can_rerank(rep):
            return gr.update(), gr.update(), (f"⚠ Rocchio needs a vector representation; "
                                              f"{rep} has none."), gr.update()
        img, feedback = editor_image(value), (list(rel), list(nonrel))
        rr = list(rerank or []) + ["rocchio"]
        items, tags, timings, _ = run_search(state, img, task, rep, k, index, rr,
                                             feedback=feedback, query_qid=qid)
        return items, tags, timings, flow_view(img, task, rep, index, rr, k, qid, feedback)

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
        status = gr.Markdown("Restoring gallery…")
        demo.load(state.gallery_status, outputs=status)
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
                        flow = gr.HTML(visible=False)  # re-ranking: before / after chart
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
                                 [results, qtags, timings, rel, nonrel, flow])
                rocchio_btn.click(rocchio, [query, task, rep, index, rerank, k, qid, rel, nonrel],
                                  [results, qtags, timings, flow])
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
          "blocked_paths": [str(_abs(cfg["user"]["dir"]) / "vectors")],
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
    ap.add_argument("--backend-port", type=int, help="connect to a persistent localhost backend")
    ap.add_argument("--offline", action="store_true", help="use cached Hugging Face weights only")
    ap.add_argument("--no-warmup", action="store_true")
    args = ap.parse_args()
    if args.backend_port is not None:
        if args.offline or args.no_warmup:
            ap.error("Set --offline and --no-warmup on the backend in split mode")
        from src.service import RemoteState
        state = RemoteState(cfg, args.backend_port)
    else:
        if args.no_warmup:
            cfg["demo"]["warmup"] = False
        state = DemoState.create(cfg, background=True)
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
