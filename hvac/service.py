"""Ingest, review, and export using the standalone PostgreSQL and media stores."""

import math
import tempfile
import time
from hashlib import sha256
from pathlib import Path
from uuid import UUID, uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw

from .matching import compare, mask_overlaps
from .media import atomic_write, copy_source, digest, file_digest, frames, json_bytes, png
from .models import CLASS_MAP


class Auditor:
    def __init__(self, store, root, models, *, research=None):
        self.store = store
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.yolo, self.sam = models
        self.research = research

    def directory(self, session):
        return self.root / f"session_{UUID(str(session))}"

    def reference(self, directory, relative, data):
        atomic_write(directory / relative, data)
        return {"path": relative, "sha256": digest(data)}

    def ingest(self, source):
        research = self.research.pipe_prompt() if self.research is not None else None
        session = uuid4()
        directory = self.directory(session)
        directory.mkdir(mode=0o700)
        original = copy_source(Path(source), directory)
        self.store.create_session(session, {"path": original.name, "sha256": file_digest(original)})
        error = None
        try:
            model_error = False
            for index, timestamp, image in frames(original):
                model_error |= self.analyze(session, index, timestamp, image, research=research)
            if model_error:
                error = "At least one model call failed. See per-frame machine evidence."
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        self.store.finish(session, error)
        return str(session), error

    def analyze(self, session, index, timestamp, image, *, research=None):
        directory = self.directory(session)
        frame = f"frame_{index:09d}"
        raw = self.reference(directory, f"raw/{frame}.png", png(image))
        pixel_hash = digest(f"{image.width}x{image.height}:RGB:".encode() + image.tobytes())
        identity = {
            "session_id": str(session),
            "frame_id": frame,
            "source_frame_index": index,
            "presentation": timestamp,
            "width": image.width,
            "height": image.height,
            "raw": raw,
            "input_sha256": pixel_hash,
            "synthetic_models": any(
                meta.get("synthetic", False) for meta, _ in (self.yolo, self.sam)
            ),
        }
        overlay = image.copy()
        draw = ImageDraw.Draw(overlay)
        yolo, detections = self.run_model(
            self.yolo, identity, lambda adapter: adapter(image.copy()), []
        )
        for detection in detections:
            left, top, right, bottom = detection["box"]
            draw.rectangle((left, top, right, bottom), outline="deepskyblue", width=2)
            draw.text((left, top), detection["id"], fill="deepskyblue")
        yolo["detections"] = detections
        candidates, coverage = [], {}

        def segment(adapter):
            options = {"phrases": research["phrases"]} if research is not None else {}
            for ordinal, candidate in enumerate(adapter(image.copy(), **options), 1):
                mask = np.asarray(candidate.mask, dtype=bool)
                if mask.shape != (image.height, image.width):
                    raise ValueError("SAM 3 mask does not align with the raw frame.")
                area = int(mask.sum())
                if not area:
                    continue
                candidate_id = f"c{ordinal}"
                mask_image = Image.fromarray(mask)
                bounds = mask_image.getbbox()
                reference = self.reference(
                    directory, f"masks/{frame}/{candidate_id}.png", png(mask_image)
                )
                candidates.append(
                    {
                        "id": candidate_id,
                        "phrase": candidate.phrase,
                        "score": candidate.score,
                        "area": area,
                        "bounds": bounds,
                        "mask": reference,
                    }
                )
                coverage[candidate_id] = mask_overlaps(mask, detections, bounds)
                overlay.paste(
                    "orange",
                    bounds,
                    mask_image.crop(bounds)
                    .convert("L")
                    .point(
                        lambda pixel: pixel * 85 // 255,
                    ),
                )
                draw.text(bounds[:2], candidate_id, fill="orange")
            return candidates

        sam, _ = self.run_model(self.sam, identity, segment, candidates)
        if research is not None:
            sam.update(phrases=research["phrases"], research=research)
        sam["candidates"] = candidates
        incomplete = any(result["status"] != "ok" for result in (yolo, sam))
        comparison = {
            **identity,
            "status": "incomplete" if incomplete else "ok",
            "threshold": 0.8,
            "candidates": [] if incomplete else compare(candidates, detections, coverage),
        }
        overlay_ref = self.reference(directory, f"overlays/{frame}.png", png(overlay))
        self.store.insert_frame(
            session, frame, index, {**identity, "overlay": overlay_ref}, yolo, sam, comparison
        )
        return incomplete

    @staticmethod
    def run_model(model, identity, operation, fallback):
        metadata, adapter = model
        started = time.perf_counter()
        result = {**identity, **metadata, "status": "ok"}
        try:
            value = operation(adapter)
        except Exception as exc:
            value = fallback
            result.update(status="error", error=f"{type(exc).__name__}: {exc}")
        result["elapsed_seconds"] = time.perf_counter() - started
        return result, value

    def review(
        self,
        session,
        frame,
        revision,
        request,
        reviewer,
        outcome,
        annotations,
        *,
        image_hash=None,
        sync=True,
    ):
        reviewer = reviewer.strip()
        if not 1 <= len(reviewer) <= 128:
            raise ValueError("Enter a reviewer name of 1–128 characters.")
        if outcome not in {"labels", "no_defect", "unassessable", "reject_suggestions"}:
            raise ValueError("Choose a review outcome.")
        with self.store.connect() as conn:
            row = self.store.frame(conn, session, frame)
        if image_hash is not None and row["evidence"]["input_sha256"] != image_hash:
            raise ValueError("The frame image changed. Reload it before reviewing.")
        if outcome == "labels":
            approved = self.validate_labels(row, annotations)
        else:
            approved = []
        for label in approved:
            if "polygon" in label:
                mask = Image.new("1", (row["evidence"]["width"], row["evidence"]["height"]))
                ImageDraw.Draw(mask).polygon([tuple(point) for point in label["polygon"]], fill=1)
                if not mask.getbbox():
                    raise ValueError("Outline does not cover any source pixels.")
                encoded = png(mask)
                relative = f"masks/{frame}/human_{digest(encoded)}.png"
                label["mask"] = self.reference(self.directory(session), relative, encoded)
        self.store.review(
            session,
            frame,
            revision,
            request,
            reviewer,
            {
                "outcome": outcome,
                "annotations": approved,
                "rejected_candidate_ids": self.rejected_candidates(row, outcome, approved),
            },
            image_hash=image_hash,
        )
        if not sync:
            return None
        try:
            return self.sync_annotation(session, frame)
        except OSError as exc:
            raise OSError("Review saved. Reload the frame to repair its download.") from exc

    @staticmethod
    def rejected_candidates(row, outcome, approved):
        if outcome not in {"labels", "no_defect", "reject_suggestions"}:
            return []
        kept = {label.get("candidate") for label in approved}
        return [
            candidate["id"]
            for candidate in row["sam3_result"]["candidates"]
            if candidate["id"] not in kept
        ]

    @staticmethod
    def validate_labels(row, annotations):
        if not isinstance(annotations, list) or not 1 <= len(annotations) <= 100:
            raise ValueError("Approve 1–100 labels or choose No defect explicitly.")
        candidates = {x["id"]: x for x in row["sam3_result"]["candidates"]}
        labels = []
        for annotation in annotations:
            if (
                not isinstance(annotation, dict)
                or annotation.get("class") not in CLASS_MAP.values()
            ):
                raise ValueError("Each label needs class hole or open_insulation.")
            label = {"class": annotation["class"]}
            candidate_id = annotation.get("candidate")
            polygon = annotation.get("polygon")
            if candidate_id is not None and (
                not isinstance(candidate_id, str) or candidate_id not in candidates
            ):
                raise ValueError("Unknown candidate ID for this frame.")
            if polygon is None:
                if candidate_id is None:
                    raise ValueError("Provide a polygon or candidate ID.")
                candidate = candidates[candidate_id]
                label.update(mask=candidate["mask"], bounds=candidate["bounds"])
            else:
                width, height = row["evidence"]["width"], row["evidence"]["height"]
                if not isinstance(polygon, list) or not 3 <= len(polygon) <= 512:
                    raise ValueError("Provide 3–512 polygon vertices.")
                for point in polygon:
                    if (
                        not isinstance(point, list)
                        or len(point) != 2
                        or any(type(x) not in (int, float) or not math.isfinite(x) for x in point)
                        or not (0 <= point[0] <= width and 0 <= point[1] <= height)
                    ):
                        raise ValueError(
                            "Polygon vertices must be finite source-pixel coordinates."
                        )
                if not sum(
                    a[0] * b[1] - b[0] * a[1]
                    for a, b in zip(polygon, polygon[1:] + polygon[:1], strict=True)
                ):
                    raise ValueError("Polygon must enclose nonzero area.")
                label["polygon"] = polygon
            if candidate_id is not None:
                label["candidate"] = candidate_id
            detection_id = annotation.get("confirmed_detection")
            if detection_id is not None:
                eligible = any(
                    match["candidate_id"] == candidate_id
                    and match["matched_detection_id"] == detection_id
                    and match["status"] == "same_defect_and_pipe_confirmation_required"
                    for match in row["comparison_result"]["candidates"]
                )
                if not eligible:
                    raise ValueError("Only a single eligible 80% match can be confirmed.")
                label["confirmed_detection"] = detection_id
            labels.append(label)
        return labels

    @staticmethod
    def annotation(row, approved):
        if approved is None:
            return None
        return {
            **{k: v for k, v in row["evidence"].items() if k != "overlay"},
            "revision": approved["revision"],
            "reviewer": approved["reviewer"],
            "approved_at": approved["approved_at"].isoformat(),
            "annotations": approved["annotations"],
        }

    def approval_download(self, payload, data):
        frame, revision = payload["frame_id"], payload["revision"]
        checksum = digest(data)
        path = (
            self.directory(payload["session_id"])
            / "annotations"
            / "versions"
            / (f"{frame}-r{revision}-{checksum}.json")
        )
        if not path.exists() or file_digest(path) != checksum:
            atomic_write(path, data)
        return path

    def sync_annotation(self, session, frame):
        with self.store.connect() as conn:
            row = self.store.frame(conn, session, frame, lock=True)
            payload = self.annotation(row, self.store.approved(conn, session, frame))
            path = self.directory(session) / "annotations" / f"{frame}.json"
            if payload is None:
                path.unlink(missing_ok=True)
                return None
            data = json_bytes(payload)
            if not path.exists() or file_digest(path) != digest(data):
                atomic_write(path, data)
            return str(path)

    def export(self, session, *, training=False):
        directory = self.directory(session)
        export_dir = directory / "exports"
        export_dir.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=export_dir, suffix=".zip", delete=False) as file:
            path = Path(file.name)
        try:
            with self.store.connect() as conn, ZipFile(path, "w", ZIP_DEFLATED) as archive:
                conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                session_row = conn.execute(
                    "SELECT * FROM hvac.sessions WHERE session_id=%s", (session,)
                ).fetchone()
                if session_row is None:
                    raise ValueError("Session does not exist.")
                manifest = {
                    "session_id": str(session),
                    "export": "training" if training else "evidence",
                    "files": {},
                }

                def write(name, data):
                    archive.writestr(name, data)
                    manifest["files"][name] = digest(data)

                def include(reference):
                    name = reference["path"]
                    if name in manifest["files"]:
                        return
                    with (directory / name).open("rb") as stream, archive.open(name, "w") as member:
                        checksum = sha256()
                        while chunk := stream.read(1024 * 1024):
                            checksum.update(chunk)
                            member.write(chunk)
                    if checksum.hexdigest() != reference["sha256"]:
                        raise ValueError(f"Evidence checksum mismatch for {name}.")
                    manifest["files"][name] = reference["sha256"]

                if not training:
                    write("session.json", json_bytes({**session_row, "session_id": str(session)}))
                    include(session_row["source"])
                with conn.cursor(name="hvac_export_frames") as cursor:
                    cursor.itersize = 4
                    cursor.execute(
                        "SELECT * FROM hvac.frames WHERE session_id=%s ORDER BY source_frame_index",
                        (session,),
                    )
                    for row in cursor:
                        frame = row["frame_id"]
                        annotation = self.annotation(row, self.store.approved(conn, session, frame))
                        if annotation is not None:
                            include(annotation["raw"])
                            for label in annotation["annotations"]:
                                if "mask" in label:
                                    include(label["mask"])
                            write(f"annotations/{frame}.json", json_bytes(annotation))
                        if not training:
                            include(row["evidence"]["raw"])
                            include(row["evidence"]["overlay"])
                            for candidate in row["sam3_result"]["candidates"]:
                                include(candidate["mask"])
                            history = conn.execute(
                                """SELECT revision, reviewer, reviewed_at::text, request_id::text, decision
                                   FROM hvac.review_events WHERE session_id=%s AND frame_id=%s ORDER BY revision""",
                                (session, frame),
                            ).fetchall()
                            for event in history:
                                for label in event["decision"]["annotations"]:
                                    if "mask" in label:
                                        include(label["mask"])
                            write(
                                f"evidence/{frame}.json",
                                json_bytes(
                                    {
                                        **{
                                            key: val
                                            for key, val in row.items()
                                            if key != "session_id"
                                        },
                                        "session_id": str(session),
                                        "review_history": history,
                                    }
                                ),
                            )
                archive.writestr("manifest.json", json_bytes(manifest))
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return str(path)
