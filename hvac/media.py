"""Canonical intake and atomic file writes for the HVAC workspace."""

import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

from PIL import Image, ImageOps

MAX_BYTES = 200 * 1024**2
MAX_PIXELS = 4096 * 4096
PHOTO_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_bytes(payload):
    return (json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def png(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def copy_source(source, directory):
    extension = source.suffix.lower()
    if extension not in PHOTO_EXTENSIONS | VIDEO_EXTENSIONS:
        raise ValueError("Use a JPG, PNG, WebP, MP4 or MOV file.")
    if not 0 < source.stat().st_size <= MAX_BYTES:
        raise ValueError("Media must be between 1 byte and 200 MiB.")
    target = directory / ("source" + extension)
    with source.open("rb") as incoming, target.open("xb") as outgoing:
        shutil.copyfileobj(incoming, outgoing)
    return target


def frames(source):
    """Yield index, exact source PTS metadata (video only), and RGB pixels."""
    if source.suffix in PHOTO_EXTENSIONS:
        with Image.open(source) as photo:
            if photo.width * photo.height > MAX_PIXELS or getattr(photo, "is_animated", False):
                raise ValueError("Use a still photo no larger than 16 megapixels.")
            yield 0, None, ImageOps.exif_transpose(photo).convert("RGB")
        return

    # Decode in presentation order. showinfo after select reports the PTS of
    # the actual pixels written out, including variable-rate and rotated clips.
    with tempfile.TemporaryDirectory(dir=source.parent) as scratch:
        output = Path(scratch)
        command = [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-nostats",
            "-xerror",
            "-copyts",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-vf",
            "select=not(mod(n\\,5)),showinfo",
            "-fps_mode",
            "passthrough",
            "-frames:v",
            "721",
            "-threads",
            "1",
            str(output / "%06d.png"),
        ]
        # Probe coded geometry before decoding to temporary PNGs.
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "json",
                str(source),
            ],
            check=True,
            capture_output=True,
            timeout=30,
        )
        streams = json.loads(probe.stdout)["streams"]
        if not streams or max(streams[0].values()) > 1920:
            raise ValueError("Use a video with a coded long edge of at most 1920 pixels.")
        result = subprocess.run(command, capture_output=True, text=True, timeout=180)
        if result.returncode:
            raise ValueError("FFmpeg could not decode the video.")
        time_bases = set(re.findall(r"config in time_base: (\d+/\d+)", result.stderr))
        timestamps = re.findall(r"showinfo[^\n]*?\bn:\s*\d+\s+pts:\s*(\S+)", result.stderr)
        images = sorted(output.glob("*.png"))
        # The filter can log one extra frame if the muxer stops at its limit.
        if not 1 <= len(images) <= 720 or len(timestamps) != len(images) or len(time_bases) != 1:
            raise ValueError(
                "Use a clip with at most 720 samples and valid presentation timestamps."
            )
        time_base = Fraction(time_bases.pop())
        pts_values = [int(pts) for pts in timestamps]
        if any(b < a for a, b in zip(pts_values, pts_values[1:], strict=False)):
            raise ValueError("Video presentation timestamps must be nondecreasing.")
        for sample, (pts, path) in enumerate(zip(pts_values, images, strict=True)):
            with Image.open(path) as image:
                yield (
                    sample * 5,
                    {
                        "source_pts": pts,
                        "time_base": str(time_base),
                        "timestamp_ms": round(pts * time_base * 1000),
                    },
                    image.convert("RGB"),
                )
