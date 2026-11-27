"""Explicitly labelled fake adapters and optional real checkpoint adapters."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .media import file_digest

PHRASES = ("pipe insulation", "exposed copper pipe")
VIP_SHA256 = "6582ed2545e7a78fc8d551ac43ed25ab2d3d6f9bca1e545d214d9457e4f4f9ba"
CLASS_MAP = {0: "hole", 1: "open_insulation"}


@dataclass
class Candidate:
    phrase: str
    score: float
    mask: np.ndarray


def fake_models():
    def yolo(image):
        width, height = image.size
        return (
            [
                {
                    "id": "d1",
                    "class": "open_insulation",
                    "score": 0.9,
                    "box": [width // 8, height // 8, width // 2, height // 2],
                }
            ]
            if width >= 8 and height >= 8
            else []
        )

    def sam(image, *, phrases=PHRASES):
        width, height = image.size
        if min(width, height) >= 8:
            for left, right in ((width // 4, width // 2), (width * 3 // 4, width)):
                mask = np.zeros((height, width), dtype=bool)
                mask[height // 4 : height // 2, left:right] = True
                yield Candidate(phrases[-1], 0.8, mask)

    return ({"model": "FAKE YOLO", "synthetic": True}, yolo), (
        {"model": "FAKE SAM 3", "phrases": PHRASES, "synthetic": True},
        sam,
    )


def real_models(weights, revision, device):
    import re

    import torch
    from transformers import Sam3Model, Sam3Processor
    from ultralytics import YOLO

    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Pin SAM 3 to a full Hugging Face commit SHA.")
    weights = Path(weights).resolve()
    if weights.suffix != ".pt" or file_digest(weights) != VIP_SHA256:
        raise ValueError("YOLO checkpoint does not match the verified VIP artifact SHA-256.")
    detector = YOLO(str(weights), task="detect")
    if detector.names != CLASS_MAP:
        raise ValueError("YOLO checkpoint class map differs from the verified class map.")
    sam_identity = "facebook/sam3"
    processor = Sam3Processor.from_pretrained(sam_identity, revision=revision)
    model = Sam3Model.from_pretrained(sam_identity, revision=revision).to(device).eval()

    def yolo(image):
        boxes = detector.predict(image, conf=0.25, iou=0.7, device=device, verbose=False)[0].boxes
        return [
            {"id": f"d{index}", "class": CLASS_MAP[int(label)], "score": score, "box": coords}
            for index, (coords, label, score) in enumerate(
                zip(
                    boxes.xyxy.cpu().tolist(),
                    boxes.cls.cpu().tolist(),
                    boxes.conf.cpu().tolist(),
                    strict=True,
                )
            )
        ]

    def sam(image: Image.Image, *, phrases=PHRASES):
        for phrase in phrases:
            inputs = processor(images=image, text=phrase, return_tensors="pt").to(device)
            with torch.inference_mode():
                outputs = model(**inputs)
                result = processor.post_process_instance_segmentation(
                    outputs,
                    threshold=0.5,
                    mask_threshold=0.5,
                    target_sizes=[(image.height, image.width)],
                )[0]
            for mask, score in zip(result["masks"].cpu(), result["scores"].cpu(), strict=True):
                yield Candidate(phrase, float(score), mask.numpy().astype(bool, copy=False))

    return (
        (
            {
                "model": "VIP YOLO11m split 1",
                "sha256": VIP_SHA256,
                "confidence": 0.25,
                "internal_iou": 0.7,
            },
            yolo,
        ),
        (
            {
                "model": sam_identity,
                "revision": revision,
                "phrases": PHRASES,
                "score_threshold": 0.5,
                "mask_threshold": 0.5,
            },
            sam,
        ),
    )
