"""The demo: drop any image, the model finds the type of exam, answers, shows where it looked, or refuses.

    pip install -r requirements-demo.txt
    python -m app.demo --run runs/h2_multi_s42            # http://127.0.0.1:7860
    python -m app.demo --run runs/h2_multi_s42 --share    # public link for 1 week (use it on Kaggle)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gradio as gr
import matplotlib
import numpy as np
from PIL import Image

from app.predictor import Diagnoser, Diagnosis

EXAMS = {"chestxray14": "Chest X-ray", "brats2020": "Brain MRI slice", "ham10000": "Skin lesion"}
AUTOMATIC = "Automatic"
NOTICE = "*Research and teaching demo, **not a medical device**. Do not use it for a real diagnosis.*"
INTRO = """# Medical Visual Prompt Tuning
One frozen Vision Transformer, three exams. Drop an image: the model finds which exam it is, gives its answer
and shows where it looked. If the image is none of the three, it refuses."""
MRI_NOTE = ("\n\nThe MRI model was trained on slices with FLAIR, T1ce and T2 as the three colour channels. "
            "An ordinary grey MRI picture is a different input.")


def explain(result: Diagnosis, chosen: bool) -> str:
    if result.task is None:
        nearest = min(result.scores, key=result.scores.get)
        return ("## Image refused\nThis does not look like a chest X-ray, a brain MRI slice or a skin lesion, so the "
                f"model gives no diagnosis.\n\nNearest exam: {EXAMS[nearest]}, but {result.scores[nearest]:.2f} times "
                "the accepted distance. If it really is one of the three, choose the exam yourself.\n\n" + NOTICE)
    lines = [f"## {EXAMS[result.task]}" + (" (chosen by you)" if chosen else " (detected)")]
    if result.confident:
        lines.append(f"**{result.possible[0]}**, the only diagnosis the model cannot rule out.")
    elif result.task == "chestxray14":
        lines.append("**Findings to check:** " + (", ".join(result.possible) or "none"))
    else:
        lines.append(f"**Not sure: ask a doctor.** Possible: {', '.join(result.possible)}.")
    if result.unverified:
        lines.append(f"Too few validation cases to rule out: {', '.join(result.unverified)}.")
    if result.task == "brats2020":
        lines.append(MRI_NOTE.strip())
    return "\n\n".join([*lines, NOTICE])


def overlay(image: Image.Image, heatmap: np.ndarray, strength: float = 0.45) -> Image.Image:
    heat = matplotlib.colormaps["jet"](heatmap)[..., :3]
    return Image.fromarray(((1 - strength) * np.asarray(image) + strength * 255 * heat).astype(np.uint8))


def respond(diagnoser: Diagnoser, image: Image.Image | None, exam: str, heatmap: str):
    if image is None:
        return "Drop an image to start.", None, None
    task = next((t for t, name in EXAMS.items() if name == exam), None)
    result = diagnoser.diagnose(image, task, "gradcam" if heatmap == "Grad-CAM" else "rollout")
    picture = None if result.heatmap is None else overlay(result.image, result.heatmap)
    return explain(result, chosen=task is not None), result.probabilities or None, picture


def build_page(diagnoser: Diagnoser, examples: Path | None = None) -> gr.Blocks:
    with gr.Blocks(title="Medical Visual Prompt Tuning") as page:
        gr.Markdown(INTRO)
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="pil", label="Image", height=360)
                exam = gr.Radio([AUTOMATIC, *EXAMS.values()], value=AUTOMATIC, label="Exam")
                heatmap = gr.Radio(["Grad-CAM", "Attention rollout"], value="Grad-CAM", label="Heatmap")
                if examples is not None:
                    paths = sorted(str(p) for p in examples.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
                    gr.Examples(paths, image, label="Examples")
            with gr.Column():
                message = gr.Markdown("Drop an image to start.")
                picture = gr.Image(label="Where the model looked", height=300)
                probabilities = gr.Label(label="Probabilities", num_top_classes=5)
        for source in (image, exam, heatmap):
            source.change(lambda *values: respond(diagnoser, *values), [image, exam, heatmap],
                          [message, probabilities, picture])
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
                                                          theme=gr.themes.Soft(), allowed_paths=allowed)


if __name__ == "__main__":
    main()
