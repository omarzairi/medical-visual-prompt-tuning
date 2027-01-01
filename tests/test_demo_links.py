import io

import pytest
from PIL import Image

gr = pytest.importorskip("gradio")
from app import links  # noqa: E402


class Reply:
    def __init__(self, content, status=200):
        self.content, self.status_code = content, status


def reply(monkeypatch, content, status=200):
    async def get(url, max_bytes=None):
        return Reply(content, status)
    monkeypatch.setattr(links, "async_ssrf_protected_get", get)


def test_image_link_gives_the_image(monkeypatch):
    data = io.BytesIO()
    Image.new("RGB", (30, 20), "red").save(data, "PNG")
    reply(monkeypatch, data.getvalue())
    image = links.image_from_link(" https://example.org/a.png ")
    assert image.size == (30, 20) and image.mode == "RGB"


def test_video_link_gives_a_file_with_its_extension(monkeypatch):
    reply(monkeypatch, b"video")
    path = links.video_from_link("https://example.org/scan.webm?x=1")
    assert path.endswith(".webm") and open(path, "rb").read() == b"video"


@pytest.mark.parametrize("link", ["file:///C:/secret.png", "C:/secret.png", "http://127.0.0.1:1/a.png"])
def test_local_addresses_are_refused(link):
    with pytest.raises(gr.Error):
        links.image_from_link(link)


def test_clear_errors(monkeypatch):
    reply(monkeypatch, b"<html>", 200)
    with pytest.raises(gr.Error, match="not an image"):
        links.image_from_link("https://example.org/page")
    with pytest.raises(gr.Error, match="not a video"):
        links.video_from_link("https://example.org/page")
    reply(monkeypatch, b"", 429)
    with pytest.raises(gr.Error, match="429"):
        links.image_from_link("https://example.org/a.png")
