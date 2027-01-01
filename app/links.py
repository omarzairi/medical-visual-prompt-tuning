"""Open an image or a video from a web link.

Gradio's loader refuses private addresses, so a shared demo cannot be used to read the network it runs in.
"""
from __future__ import annotations

import asyncio
import io
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import gradio as gr
from gradio.processing_utils import async_ssrf_protected_get
from PIL import Image

MAX_BYTES = 100_000_000
VIDEO_TYPES = (".mp4", ".webm", ".ogv", ".avi", ".mov", ".mkv")


def _read(link: str) -> bytes:
    if urlparse(link).scheme not in ("http", "https"):
        raise gr.Error("Paste a link that starts with https://")
    try:
        reply = asyncio.run(async_ssrf_protected_get(link, max_bytes=MAX_BYTES))
    except Exception as error:
        raise gr.Error("This link cannot be opened.") from error
    if reply.status_code != 200:
        raise gr.Error(f"The site refused this link (error {reply.status_code}).")
    return reply.content


def image_from_link(link: str) -> Image.Image:
    data = _read(link.strip())
    try:
        return Image.open(io.BytesIO(data)).convert("RGB")
    except (OSError, Image.DecompressionBombError) as error:
        raise gr.Error("This link is not an image. Use the address of the image itself.") from error


def video_from_link(link: str) -> str:
    """Path of a temporary copy: the video reader needs a file."""
    link = link.strip()
    suffix = Path(urlparse(link).path).suffix.lower()
    if suffix not in VIDEO_TYPES:
        raise gr.Error("This link is not a video. Use the address of the video file itself.")
    data = _read(link)
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as file:
        file.write(data)
    return file.name
