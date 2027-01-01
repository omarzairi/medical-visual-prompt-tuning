"""The demo: drop any image, the model finds the type of exam, answers, shows where it looked, or refuses.

    pip install -r requirements-demo.txt
    python -m app.demo --run runs/h2_multi_s42            # http://127.0.0.1:7860
    python -m app.demo --run runs/h2_multi_s42 --share    # public link for 1 week (use it on Kaggle)
"""

from __future__ import annotations

import argparse
import base64
import io
import sys
from html import escape
from pathlib import Path

import gradio as gr
import matplotlib
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

from app.links import image_from_link, video_from_link
from app.predictor import Diagnoser, Diagnosis
from app.scan import (SEQUENCES, Scan, agreement, asymmetry, hide_sequences, list_scans, load_scan,
                      tumour_probability)
from app.video import combine, is_blurry, read_frames, sharpness

EXAMS = {"chestxray14": "Chest X-ray", "brats2020": "Brain MRI", "ham10000": "Skin lesion"}
AUTOMATIC = "Detect"
N_ROWS = 5
NOTE = "Research demo, not a medical device."
FRAMES_PER_SECOND = 2                                          # frames read in a video
VIDEO_BARS = 60                                                # width of the timeline while a video is read
# Router score accepted when the exam is chosen by hand (1 when it is detected). In our first check, 90% of the
# X-rays were below 1.15 and every everyday photo above 1.5. To be set again on the full validation data.
CHOSEN_EXAM_LIMIT = 1.3
CAMERA_MEMORY = 8                                              # camera: the answer covers the last 8 images
FONT = ["system-ui", "Segoe UI", "Roboto", "sans-serif"]
THEME = gr.themes.Base(primary_hue="neutral", neutral_hue="neutral", font=FONT, radius_size="sm").set(
    body_background_fill="white", block_border_width="0px", block_shadow="none", block_padding="0px",
    button_primary_background_fill="#171717", button_primary_background_fill_hover="#404040",
    button_primary_text_color="white")
# Fixed heights: an answer, a refusal and the empty page take the same room, so nothing moves.
CSS = """
.cases {display: flex; gap: 16px; flex-wrap: wrap}
.cases figure {margin: 0; width: 150px}
.cases img {width: 150px; height: 150px; border-radius: 6px}
.cases figcaption {margin-top: 6px; font-size: 14px}
.gradio-container {width: 100% !important; max-width: 940px !important; margin: 0 auto !important}
.frame {background: var(--background-fill-secondary) !important; border-radius: 6px !important}
footer {display: none !important}
.exam label {padding: 6px 10px !important; font-size: 13px}
.answer {min-height: 292px; color: var(--body-text-color)}
.answer h2 {font-size: 24px; font-weight: 600; line-height: 1.25; margin: 2px 0 6px}
.answer p {margin: 0 0 16px; color: var(--neutral-600); font-size: 14px}
.answer .flag {display: inline-block; font-size: 12px; font-weight: 600; padding: 2px 8px; border-radius: 4px;
               background: #fde8e6; color: #9b1c13; margin-bottom: 8px}
.answer .row {display: grid; grid-template-columns: 170px 1fr 44px; gap: 12px; align-items: center;
              padding: 7px 0; font-size: 14px}
.answer .row.out {color: var(--neutral-600)}
.answer .bar {height: 6px; border-radius: 3px; background: var(--border-color-primary)}
.answer .bar i {display: block; height: 100%; border-radius: 3px; background: var(--body-text-color)}
.answer .row.out i {background: #a3a3a3}
.answer .row b {font-weight: 500; text-align: right; font-variant-numeric: tabular-nums}
.controls {align-items: center; margin: 4px 0}
.timeline {font-size: 12px; color: var(--neutral-600); min-height: 96px}
.timeline svg {display: block; width: 100%; height: 64px; margin-bottom: 6px}
.note p {font-size: 12px; color: var(--neutral-600)}
"""


def _page(title: str, detail: str = "", flag: str = "", rows: str = "") -> str:
    flag = f'<span class="flag">{escape(flag)}</span>' if flag else ""
    return f'<div class="answer">{flag}<h2>{escape(title)}</h2><p>{escape(detail)}</p>{rows}</div>'


def _rows(result: Diagnosis) -> str:
    """The most likely labels. Grey = the model rules it out."""
    kept = {*result.possible, *result.unverified}
    return "".join(
        f'<div class="row{"" if name in kept else " out"}"><span>{escape(name)}</span>'
        f'<span class="bar"><i style="width:{100 * p:.0f}%"></i></span><b>{p:.0%}</b></div>'
        for name, p in list(result.probabilities.items())[:N_ROWS])


def does_not_fit(result: Diagnosis) -> bool:
    """The exam was chosen by hand, but the image is too far from what the model learned."""
    return result.task is not None and result.scores.get(result.task, 0) > CHOSEN_EXAM_LIMIT


def _not_this_exam(task: str) -> str:
    name = "skin lesion" if task == "ham10000" else EXAMS[task].replace("Chest", "chest").replace("Brain", "brain")
    return _page(f"Not a {name}?", "This image is unlike the ones the model learned from, so it gives no answer.",
                 "Refused")


def explain(result: Diagnosis, known_exam: bool = False) -> str:
    """One title, at most one line of detail. The flag is for exceptions only: refused, or not sure."""
    if result.task is None:
        return _page("Unknown image", "This does not look like the scans the model knows. "
                     "If it is one, choose the exam yourself.", "Refused")
    exam, rows = EXAMS[result.task], _rows(result)
    if not known_exam and does_not_fit(result):
        return _not_this_exam(result.task)
    if result.task == "chestxray14":
        return _page(", ".join(result.possible[:3]) or "No finding",
                     f"{exam}. {len(result.possible)} findings to check.", rows=rows)
    if result.confident:
        return _page(result.possible[0], exam, rows=rows)
    possible = len(result.possible) + len(result.unverified)
    return _page(f"Possibly {result.possible[0].lower()}", f"{exam}. {possible} diagnoses are still possible.",
                 "Needs a doctor", rows)


def overlay(result: Diagnosis) -> Image.Image:
    """The heatmap over the image; cold areas stay untouched so the image remains readable."""
    image = np.asarray(result.image, float)
    if result.task == "brats2020":                      # show FLAIR, not the 3 modalities as colours
        image = np.repeat(image[..., :1], 3, axis=2)
    heat = 255 * matplotlib.colormaps["inferno"](0.25 + 0.65 * result.heatmap)[..., :3]
    strength = 0.65 * result.heatmap[..., None]
    return Image.fromarray(((1 - strength) * image + strength * heat).astype(np.uint8))


def similar_cases(result: Diagnosis) -> str:
    """The most similar training images, with the diagnosis confirmed for each."""
    if not result.similar:
        return ""
    figures = []
    for picture, name, _ in result.similar:
        data = io.BytesIO()
        picture.save(data, "PNG")
        source = "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()
        figures.append(f'<figure><img src="{source}" alt=""><figcaption>{escape(name)}</figcaption></figure>')
    return f'<h3>Similar confirmed cases</h3><div class="cases">{"".join(figures)}</div>'


def _task(exam: str) -> str | None:
    return next((t for t, name in EXAMS.items() if name == exam), None)


def respond(diagnoser: Diagnoser, image: Image.Image | None, exam: str) -> tuple:
    """(answer, heatmap, similar cases)"""
    if image is None:
        return _page("No image yet"), None, ""
    result = diagnoser.diagnose(image, _task(exam))
    if result.heatmap is None or does_not_fit(result):
        return explain(result), None, ""
    return explain(result), overlay(result), similar_cases(result)


def diagnose_image(diagnoser: Diagnoser, image: Image.Image | None, exam: str) -> dict:
    """The same answer as the page, as data for another program or an AI agent."""
    if image is None:
        raise gr.Error("Give an image.")
    result = diagnoser.diagnose(image, _task(exam))
    if result.task is None or does_not_fit(result):
        return {"status": "refused", "reason": "The image is unlike the exams the model learned from.", "note": NOTE}
    return {"status": "answer", "exam": EXAMS[result.task], "possible_diagnoses": result.possible + result.unverified,
            "needs_doctor": not result.confident,
            "probabilities": {name: round(p, 3) for name, p in result.probabilities.items()},
            "similar_confirmed_cases": [{"diagnosis": name, "similarity": round(s, 2)}
                                        for _, name, s in result.similar],
            "note": NOTE}


VIEWS = ("MRI", "Doctor's outline", "Left/right difference")


def timeline(scan: Scan, probabilities: list[float], position: int) -> str:
    """One bar per slice: tumour probability. The red line under it is the doctor's outline."""
    n = len(scan.slices)
    bars = "".join(f'<rect x="{i}" y="{50 * (1 - p):.1f}" width="0.8" height="{50 * p:.1f}" '
                   f'fill="{"#171717" if i == position else "#a3a3a3"}"/>' for i, p in enumerate(probabilities))
    truth = "".join(f'<rect x="{i}" y="55" width="1" height="4" fill="#c0392b"/>'
                    for i in np.flatnonzero(scan.has_tumour))
    text = "Bars: tumour probability per slice. Red: slices where doctors outlined a tumour."
    score = agreement(probabilities, scan.has_tumour) if len(probabilities) == n else None
    if score is not None:
        text += f" Agreement (AUC): {score:.2f}."
    return (f'<div class="timeline"><svg viewBox="0 0 {n} 60" preserveAspectRatio="none">{bars}{truth}</svg>'
            f'{text}</div>')


def scan_picture(scan: Scan, position: int, shown: list[str], view: str) -> Image.Image:
    """The first sequence shown, turned so that the brain stands upright."""
    image = scan.slices[position]
    grey = image[..., SEQUENCES.index(next(s for s in SEQUENCES if s in shown))].astype(float)
    picture = np.repeat(grey[..., None], 3, axis=2)
    if view == VIEWS[1]:
        inside = scan.masks[position] > 0
        edge = inside & ~binary_erosion(inside)
        picture[edge] = (231, 76, 60)
    elif view == VIEWS[2]:
        heat = asymmetry(hide_sequences(image, shown))[..., None]
        picture = (1 - 0.7 * heat) * picture + 0.7 * heat * 255 * matplotlib.colormaps["inferno"](
            0.25 + 0.65 * heat[..., 0])[..., :3]
    return Image.fromarray(np.rot90(picture).astype(np.uint8)).resize((480, 480))


def play(diagnoser: Diagnoser, root: Path, patient: str, shown: list[str], view: str):
    """Read the scan from bottom to top; the page updates after every slice. Controls unlock at the end."""
    scan, results = load_scan(root, patient, step=2), []
    for i, image in enumerate(scan.slices):
        results.append(diagnoser.diagnose(Image.fromarray(hide_sequences(image, shown)), "brats2020", heatmap=None))
        state = (scan, shown, list(results))               # a copy: later slices must not change it
        done = i == len(scan.slices) - 1
        yield (gr.Slider(value=i, maximum=len(scan.slices) - 1, interactive=done), gr.Radio(interactive=done),
               gr.Button(interactive=done), *show_slice(state, i, view), state)


def show_slice(state, position: int, view: str) -> tuple[Image.Image | None, str, str]:
    if state is None:
        return None, _page("No scan yet", "Choose a patient and press Start scan."), ""
    scan, shown, results = state
    i = min(int(position), len(results) - 1)
    probabilities = [tumour_probability(r.probabilities) for r in results]
    return scan_picture(scan, i, shown, view), explain(results[i], known_exam=True), timeline(scan, probabilities, i)


def build_scan_tab(diagnoser: Diagnoser, scans: Path) -> None:
    patients = list_scans(scans)
    if not patients:
        raise ValueError(f"no test patient in {scans}")
    state = gr.State()
    with gr.Row(elem_classes="controls"):
        patient = gr.Dropdown(patients, value=patients[0], show_label=False, container=False, min_width=200)
        shown = gr.CheckboxGroup(SEQUENCES, value=list(SEQUENCES), show_label=False, container=False,
                                 min_width=240, elem_classes="exam")
        start = gr.Button("Start scan", variant="primary", size="md", min_width=120, scale=0)
    with gr.Row(equal_height=False):
        with gr.Column(min_width=280):
            picture = gr.Image(show_label=False, height=300, interactive=False, buttons=[], elem_classes="frame")
            position = gr.Slider(0, 1, 0, step=1, label="Slice", interactive=False, buttons=[])
            view = gr.Radio(VIEWS, value=VIEWS[0], show_label=False, container=False, elem_classes="exam")
        with gr.Column(min_width=280):
            answer = gr.HTML(_page("No scan yet", "Choose a patient and press Start scan."))
            line = gr.HTML('<div class="timeline"></div>')
    outputs = [picture, answer, line]
    shown.change(lambda s: gr.Button(interactive=bool(s)), shown, start,
                 show_progress="hidden", api_visibility="private")
    start.click(lambda *values: (yield from play(diagnoser, scans, *values)), [patient, shown, view],
                [position, view, start, *outputs, state], show_progress="hidden", api_visibility="private")
    position.input(show_slice, [state, position, view], outputs, show_progress="hidden", api_visibility="private")
    view.input(show_slice, [state, position, view], outputs, show_progress="hidden", api_visibility="private")


def _moments(flags: list[bool], per_second: float) -> str:
    """[True, True, False] at 2 frames per second -> "0–1 s"."""
    edges = np.flatnonzero(np.diff([0, *map(int, flags), 0]))
    return ", ".join(f"{start / per_second:g}–{end / per_second:g} s" for start, end in edges.reshape(-1, 2))


def video_timeline(results: list[Diagnosis | None], answer: Diagnosis | None, total: int,
                   per_second: float = FRAMES_PER_SECOND) -> str:
    """One bar per frame: probability of the final diagnosis. Red marks: refused. Gaps: blurry."""
    top = next(iter(answer.probabilities), None) if answer else None
    mri = answer is not None and answer.task == "brats2020"    # there, the bars show the tumour of any kind
    unknown = [r is not None and r.task is None for r in results]
    bars, used = "", 0
    for i, r in enumerate(results):
        if unknown[i]:
            bars += f'<rect x="{i}" y="55" width="0.8" height="4" fill="#c0392b"/>'
        elif r is not None and top in r.probabilities:
            height = 50 * (tumour_probability(r.probabilities) if mri else r.probabilities[top])
            used += 1
            bars += f'<rect x="{i}" y="{50 - height:.1f}" width="0.8" height="{height:.1f}" fill="#171717"/>'
    name = "tumour" if mri else top
    text = [f"Bars: probability of {escape(name.lower())}, {used} of {len(results)} frames"] if top \
        else [f"{len(results)} frames"]
    if any(r is None for r in results):
        text.append(f"{sum(r is None for r in results)} blurry")
    if any(unknown):
        text.append(f"Not recognised: {_moments(unknown, per_second)}")
    return (f'<div class="timeline"><svg viewBox="0 0 {max(total, len(results), 1)} 60" preserveAspectRatio="none">'
            f'{bars}</svg>{". ".join(text)}.</div>')


def read_frame(diagnoser: Diagnoser, image: Image.Image, task: str | None, seen: list[float]) -> Diagnosis | None:
    """The answer for one frame, None if it is blurry. `seen` holds the sharpness of the frames so far."""
    value = sharpness(image)
    result = None if is_blurry(value, seen) else diagnoser.diagnose(image, task, heatmap=None)
    if result is not None and does_not_fit(result):
        result = Diagnosis(None, result.scores, image=result.image)
    if result is None or result.task is not None:              # an unknown scene says nothing about the exam
        seen.append(value)
    return result


def explain_frames(results: list[Diagnosis | None], task: str | None = None) -> str:
    answer = combine(results)
    if answer is not None and answer.task is None and task is not None:
        return _not_this_exam(task)
    return _page("Too blurry", "Hold the camera still.") if answer is None else explain(answer)


def watch(diagnoser: Diagnoser, path: str | None, exam: str):
    """Read a video file; the answer gets steadier as frames come in."""
    if path is None:
        yield _page("No video yet"), '<div class="timeline"></div>'
        return
    task, results, seen = _task(exam), [], []
    for _, image in read_frames(path, FRAMES_PER_SECOND):
        results.append(read_frame(diagnoser, image, task, seen))
        yield explain_frames(results, task), video_timeline(results, combine(results), VIDEO_BARS)
    yield explain_frames(results, task), video_timeline(results, combine(results), len(results))


def look(diagnoser: Diagnoser, image: Image.Image | None, exam: str, memory: tuple | None):
    """One camera image. The answer covers the last few seconds; changing the exam starts again."""
    if image is None:
        return _page("Camera off"), None
    old_exam, results, seen = memory or (exam, [], [])
    results, seen = (list(results), list(seen)) if old_exam == exam else ([], [])
    results.append(read_frame(diagnoser, image, _task(exam), seen))
    results, seen = results[-CAMERA_MEMORY:], seen[-CAMERA_MEMORY:]
    return explain_frames(results, _task(exam)), (exam, results, seen)


def build_video_tab(diagnoser: Diagnoser) -> None:
    with gr.Row(equal_height=False):
        with gr.Column(min_width=280):
            video = gr.Video(show_label=False, height=300, sources=["upload"], buttons=[], elem_classes="frame")
            link = gr.Textbox(placeholder="Or paste a link, then Enter", show_label=False, container=False, lines=1,
                              max_lines=1)
            exam = gr.Radio([AUTOMATIC, *EXAMS.values()], value=AUTOMATIC, show_label=False, container=False,
                            elem_classes="exam")
        with gr.Column(min_width=280):
            answer = gr.HTML(_page("No video yet"))
            line = gr.HTML('<div class="timeline"></div>')
    open_link(link, video_from_link, video, answer)
    for source in (video, exam):
        source.change(lambda *values: (yield from watch(diagnoser, *values)), [video, exam], [answer, line],
                      show_progress="hidden", trigger_mode="always_last", api_visibility="private")


def build_camera_tab(diagnoser: Diagnoser) -> None:
    memory = gr.State()
    with gr.Row(equal_height=False):
        with gr.Column(min_width=280):
            camera = gr.Image(type="pil", show_label=False, height=300, sources=["webcam"], streaming=True, buttons=[],
                              elem_classes="frame")
            exam = gr.Radio([AUTOMATIC, *EXAMS.values()], value=AUTOMATIC, show_label=False, container=False,
                            elem_classes="exam")
        with gr.Column(min_width=280):
            answer = gr.HTML(_page("Camera off"))
    camera.stream(lambda *values: look(diagnoser, *values), [camera, exam, memory], [answer, memory],
                  stream_every=1, show_progress="hidden", concurrency_limit=1, api_visibility="private")


def open_link(link: gr.Textbox, load, target: gr.Image | gr.Video, answer: gr.HTML) -> None:
    """Load the pasted link into `target`. Some sites are slow: say that it is opening."""
    hidden = {"show_progress": "hidden", "api_visibility": "private"}
    opening = link.submit(lambda: _page("Opening the link"), None, answer, **hidden)
    opening.then(load, link, target, **hidden).failure(lambda: _page("The link did not open"), None, answer, **hidden)


def build_image_tab(diagnoser: Diagnoser, examples: Path | None) -> None:
    with gr.Row(equal_height=False):
        with gr.Column(min_width=280):
            image = gr.Image(type="pil", show_label=False, height=300, sources=["upload"], buttons=[],
                             elem_classes="frame")
            link = gr.Textbox(placeholder="Or paste a link, then Enter", show_label=False, container=False, lines=1,
                              max_lines=1)
            exam = gr.Radio([AUTOMATIC, *EXAMS.values()], value=AUTOMATIC, show_label=False, container=False,
                            elem_classes="exam")
            if examples is not None:
                paths = sorted(str(p) for p in examples.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
                gr.Examples(paths, image, label="Examples")
        with gr.Column(min_width=280):
            answer = gr.HTML(_page("No image yet"))
            picture = gr.Image(show_label=False, height=260, interactive=False, buttons=[],
                               elem_classes="frame")
    similar = gr.HTML()
    open_link(link, image_from_link, image, answer)
    for source in (image, exam):
        source.change(lambda *values: respond(diagnoser, *values), [image, exam], [answer, picture, similar],
                      show_progress="hidden", api_visibility="private")

    def tool(image, exam):
        """Read one chest X-ray, brain MRI slice or dermoscopic skin image with a research model. Returns the
        possible diagnoses, or a refusal if the image is something else. Not a medical device.

        Args:
            image: The image to read.
            exam: "Detect" to let the model find the exam, or "Chest X-ray", "Brain MRI", "Skin lesion".
        """
        return diagnose_image(diagnoser, image, exam)

    tool.__name__ = "diagnose_image"                                       # the name agents see
    gr.Button(visible=False).click(tool, [image, exam], gr.JSON(visible=False), api_name="diagnose_image")


def build_page(diagnoser: Diagnoser, examples: Path | None = None, scans: Path | None = None) -> gr.Blocks:
    with gr.Blocks(title="Medical image demo") as page:
        gr.Markdown("# Medical image demo")
        with gr.Tab("Image"):
            build_image_tab(diagnoser, examples)
        with gr.Tab("Video"):
            build_video_tab(diagnoser)
        with gr.Tab("Camera"):
            build_camera_tab(diagnoser)
        if scans is not None:
            with gr.Tab("Live scan"):
                build_scan_tab(diagnoser, scans)
        gr.Markdown(NOTE, elem_classes="note")
    return page


def main() -> None:
    parser = argparse.ArgumentParser(description="Web demo of a trained 3-task run.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--examples", type=Path, default=None, help="folder of images to show as examples")
    parser.add_argument("--scans", type=Path, default=None, help="preprocessed BraTS2020 folder: adds the live scan")
    parser.add_argument("--share", action="store_true", help="also create a public link")
    parser.add_argument("--mcp", action="store_true", help="let AI agents call the model (Model Context Protocol)")
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()
    if args.scans and not (args.scans / "index.csv").exists():
        parser.error(f"no index.csv in {args.scans}: run `python -m data.brats_loader` first")
    allowed = [str(args.examples.resolve())] if args.examples else None
    sys.stdout.reconfigure(errors="replace")                   # Gradio prints an emoji; some Windows consoles crash
    page = build_page(Diagnoser(args.run), args.examples, args.scans)
    page.launch(share=args.share, server_port=args.port, mcp_server=args.mcp, theme=THEME, css=CSS,
                allowed_paths=allowed)


if __name__ == "__main__":
    main()
