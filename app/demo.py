"""The demo: drop any image, the model finds the type of exam, answers, shows where it looked, or refuses.

    pip install -r requirements-demo.txt
    python -m app.demo --run runs/h2_multi_s42            # http://127.0.0.1:7860
    python -m app.demo --run runs/h2_multi_s42 --share    # public link for 1 week (use it on Kaggle)
"""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path

import gradio as gr
import matplotlib
import numpy as np
from PIL import Image

from app.predictor import Diagnoser, Diagnosis

EXAMS = {"chestxray14": "Chest X-ray", "brats2020": "Brain MRI", "ham10000": "Skin lesion"}
AUTOMATIC = "Detect"
N_ROWS = 5
FONT = ["system-ui", "Segoe UI", "Roboto", "sans-serif"]
THEME = gr.themes.Base(primary_hue="neutral", neutral_hue="neutral", font=FONT, radius_size="sm").set(
    body_background_fill="white", block_border_width="0px", block_shadow="none", block_padding="0px")
# Fixed heights: an answer, a refusal and the empty page take the same room, so nothing moves.
CSS = """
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


def explain(result: Diagnosis) -> str:
    """One title, at most one line of detail. The flag is for exceptions only: refused, or not sure."""
    if result.task is None:
        return _page("Unknown image", "Not a chest X-ray, a brain MRI or a skin lesion. "
                     "If it is one, choose the exam under the image.", "Refused")
    exam, rows = EXAMS[result.task], _rows(result)
    if result.task == "chestxray14":
        return _page(", ".join(result.possible[:3]) or "No finding", f"{exam}. {len(result.possible)} findings to check.",
                     rows=rows)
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


def respond(diagnoser: Diagnoser, image: Image.Image | None, exam: str) -> tuple[str, Image.Image | None]:
    if image is None:
        return _page("No image yet"), None
    task = next((t for t, name in EXAMS.items() if name == exam), None)
    result = diagnoser.diagnose(image, task)
    return explain(result), None if result.heatmap is None else overlay(result)


def build_page(diagnoser: Diagnoser, examples: Path | None = None) -> gr.Blocks:
    with gr.Blocks(title="Medical image demo") as page:
        gr.Markdown("# Medical image demo")
        with gr.Row(equal_height=False):
            with gr.Column(min_width=280):
                image = gr.Image(type="pil", show_label=False, height=300, sources=["upload"], buttons=[],
                                 elem_classes="frame")
                exam = gr.Radio([AUTOMATIC, *EXAMS.values()], value=AUTOMATIC, show_label=False, container=False,
                                elem_classes="exam")
                if examples is not None:
                    paths = sorted(str(p) for p in examples.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
                    gr.Examples(paths, image, label="Examples")
            with gr.Column(min_width=280):
                answer = gr.HTML(_page("No image yet"))
                picture = gr.Image(show_label=False, height=260, interactive=False, buttons=[],
                                   elem_classes="frame")
        gr.Markdown("Research demo, not a medical device.", elem_classes="note")
        for source in (image, exam):
            source.change(lambda *values: respond(diagnoser, *values), [image, exam], [answer, picture],
                          show_progress="hidden")
    return page


def main() -> None:
    parser = argparse.ArgumentParser(description="Web demo of a trained 3-task run.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--examples", type=Path, default=None, help="folder of images to show as examples")
    parser.add_argument("--share", action="store_true", help="also create a public link")
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()
    allowed = [str(args.examples.resolve())] if args.examples else None
    build_page(Diagnoser(args.run), args.examples).launch(share=args.share, server_port=args.port,
                                                          theme=THEME, css=CSS, allowed_paths=allowed)


if __name__ == "__main__":
    main()
