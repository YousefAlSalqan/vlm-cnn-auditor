"""Focused standalone tests. Integration uses synthetic media and FAKE adapters."""

import json
import os
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .db import Store
from .matching import compare, mask_overlaps
from .media import atomic_write, file_digest, frames
from .models import fake_models
from .service import Auditor


class MatchingTests(unittest.TestCase):
    def test_threshold_and_ambiguity(self):
        mask = np.ones((1, 10), dtype=bool)
        candidate = {"id": "c1", "area": 10}
        for right, expected in [
            (0, "possible_miss"),
            (7, "partial_match_review"),
            (8, "same_defect_and_pipe_confirmation_required"),
            (10, "same_defect_and_pipe_confirmation_required"),
        ]:
            box = {"id": "d1", "box": [-10, -10, right, 5]}
            overlaps = mask_overlaps(mask, [box])
            self.assertEqual(overlaps, {"d1": right})
            self.assertEqual(compare([candidate], [box], {"c1": overlaps})[0]["status"], expected)
        candidates = [candidate, {"id": "c2", "area": 10}]
        self.assertEqual(
            compare(candidates, [box], {"c1": overlaps, "c2": overlaps})[0]["status"],
            "multiple_candidates_review",
        )
        second = {"id": "d2", "box": [0, 0, 1, 1]}
        self.assertEqual(
            compare([candidate], [box, second], {"c1": {"d1": 10, "d2": 1}})[0]["status"],
            "conflicting_boxes_review",
        )
        self.assertEqual(compare([candidate], [], {"c1": {}})[0]["status"], "possible_miss")


class MediaTests(unittest.TestCase):
    def test_photo_and_stride_five_pts(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            photo = path / "still.png"
            Image.new("RGB", (64, 48), "salmon").save(photo)
            [(index, timestamp, image)] = frames(photo)
            self.assertEqual((index, timestamp, image.size), (0, None, (64, 48)))
            clip = path / "clip.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=64x48:rate=10",
                    "-frames:v",
                    "12",
                    "-c:v",
                    "libx264",
                    "-output_ts_offset",
                    "2",
                    str(clip),
                ],
                check=True,
            )
            decoded = list(frames(clip))
            self.assertEqual([index for index, _, _ in decoded], [0, 5, 10])
            self.assertEqual([pts["timestamp_ms"] for _, pts, _ in decoded], [2000, 2500, 3000])
            self.assertTrue(all(image.size == (64, 48) for _, _, image in decoded))


@unittest.skipUnless(
    os.getenv("HVAC_TEST_DATABASE_URL"), "Requires dedicated disposable PostgreSQL"
)
class FakeModelIntegration(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.store = Store(os.environ["HVAC_TEST_DATABASE_URL"])
        self.store.initialize()
        self.store.check()
        self.auditor = Auditor(self.store, root / "data", fake_models())
        self.source = root / "photo.png"
        Image.new("RGB", (64, 48), "salmon").save(self.source)
        self.frame = "frame_000000000"

    def test_fake_review_revisions_recovery_and_exports(self):
        session, error = self.auditor.ingest(self.source)
        self.assertIsNone(error)
        with self.store.connect() as conn:
            row = self.store.frame(conn, session, self.frame)
            hashes = {
                row[key]["input_sha256"]
                for key in ("yolo_result", "sam3_result", "comparison_result")
            }
            self.assertEqual(len(hashes), 1)
            self.assertEqual(row["yolo_result"]["model"], "FAKE YOLO")
            self.assertEqual(row["sam3_result"]["model"], "FAKE SAM 3")
            self.assertEqual(
                [x["coverage"] for x in row["comparison_result"]["candidates"]], [1, 0]
            )
        self.assertIsNone(self.auditor.sync_annotation(session, self.frame))
        labels = [
            {"class": "open_insulation", "candidate": "c1", "confirmed_detection": "d1"},
            {"class": "hole", "polygon": [[1, 1], [15, 1], [1, 15]]},
        ]

        def approve(revision, request, outcome, annotations):
            return self.auditor.review(
                session, self.frame, revision, request, "QA", outcome, annotations
            )

        request = uuid4()

        def interrupted_write(path, data):
            if path.suffix == ".json":
                raise OSError("disk interrupted")
            return atomic_write(path, data)

        with patch("hvac.service.atomic_write", side_effect=interrupted_write):
            with self.assertRaises(OSError):
                approve(0, request, "labels", labels)
        with self.store.connect() as conn:
            self.assertEqual(self.store.approved(conn, session, self.frame)["revision"], 1)
        with ThreadPoolExecutor(max_workers=2) as pool:
            paths = list(pool.map(lambda _: approve(0, request, "labels", labels), range(2)))
        path = Path(paths[0])
        self.assertEqual(paths[0], paths[1])
        data = json.loads(path.read_bytes())
        self.assertEqual(data["revision"], 1)
        self.assertTrue(data["synthetic_models"])
        self.assertEqual(len(data["annotations"]), 2)
        self.assertEqual(data["annotations"][0]["confirmed_detection"], "d1")
        self.assertIn("polygon", data["annotations"][1])
        self.assertIn("mask", data["annotations"][1])
        directory = self.auditor.directory(session)
        mask = data["annotations"][0]["mask"]
        self.assertEqual(mask["sha256"], file_digest(directory / mask["path"]))
        with ZipFile(self.auditor.export(session, training=True)) as archive:
            self.assertIn(mask["path"], archive.namelist())
            self.assertEqual(archive.read(f"annotations/{self.frame}.json"), path.read_bytes())
        with self.assertRaisesRegex(ValueError, "reviewed elsewhere"):
            approve(0, uuid4(), "no_defect", [])
        original = path.read_bytes()
        approve(1, uuid4(), "no_defect", [])
        path.write_bytes(original)  # Simulate an old download copy after a subsequent revision.
        with ZipFile(self.auditor.export(session, training=True)) as archive:
            revised = json.loads(archive.read(f"annotations/{self.frame}.json"))
            self.assertEqual((revised["revision"], revised["annotations"]), (2, []))
        self.auditor.sync_annotation(session, self.frame)
        self.assertEqual(json.loads(path.read_bytes()), revised)
        self.assertIsNone(approve(2, uuid4(), "reject_suggestions", []))
        self.assertFalse(path.exists())
        with ZipFile(self.auditor.export(session, training=True)) as archive:
            self.assertEqual(archive.namelist(), ["manifest.json"])
        with ZipFile(self.auditor.export(session)) as archive:
            data = json.loads(archive.read(f"evidence/{self.frame}.json"))
            self.assertEqual(len(data["review_history"]), 3)
            self.assertEqual(
                data["review_history"][-1]["decision"]["rejected_candidate_ids"], ["c1", "c2"]
            )
            self.assertIn("source.png", archive.namelist())

    def test_fake_model_error_and_misaligned_mask_preserve_evidence(self):
        from .models import Candidate

        def fail(_):
            raise RuntimeError("FAKE injected YOLO failure")

        def misaligned(_):
            yield Candidate("pipe insulation", 0.5, np.ones((5, 5), dtype=bool))

        self.auditor.yolo = ({"model": "FAKE error"}, fail)
        self.auditor.sam = ({"model": "FAKE misaligned"}, misaligned)
        session, error = self.auditor.ingest(self.source)
        self.assertIsNotNone(error)
        with self.store.connect() as conn:
            row = self.store.frame(conn, session, self.frame)
            self.assertEqual(row["yolo_result"]["status"], "error")
            self.assertEqual(row["sam3_result"]["status"], "error")
            self.assertEqual(row["comparison_result"]["status"], "incomplete")
            self.assertEqual(row["comparison_result"]["candidates"], [])
            self.assertTrue(
                (self.auditor.directory(session) / row["evidence"]["raw"]["path"]).is_file()
            )

    def test_approval_downloads_are_pinned_to_the_committed_revision(self):
        from .media import json_bytes

        session, error = self.auditor.ingest(self.source)
        self.assertIsNone(error)
        pristine, _, _ = self.store.snapshot(session, self.frame)
        image_hash = pristine["evidence"]["input_sha256"]

        def approve(expected, candidate, request, *, frame_hash=image_hash):
            self.auditor.review(
                session,
                self.frame,
                expected,
                request,
                "local-review",
                "labels",
                [{"class": "open_insulation", "candidate": candidate}],
                image_hash=frame_hash,
                sync=False,
            )

        def read(expected, candidate):
            frame, event, row = self.store.snapshot(session, self.frame)
            payload = self.auditor.annotation(frame, row)
            self.assertEqual(event["revision"], expected)
            self.assertEqual(payload["revision"], expected)
            self.assertEqual(payload["input_sha256"], image_hash)
            self.assertEqual(payload["annotations"], row["annotations"])
            self.assertEqual([label["candidate"] for label in payload["annotations"]], [candidate])
            data = json_bytes(payload)
            path = self.auditor.approval_download(payload, data)
            self.assertEqual(path.read_bytes(), data)
            return path, payload

        request = uuid4()
        with self.assertRaisesRegex(ValueError, "image changed"):
            approve(0, "c1", request, frame_hash="wrong")
        approve(0, "c1", request)
        path1, approval1 = read(1, "c1")
        approve(0, "c1", request)
        self.assertEqual(read(1, "c1"), (path1, approval1))
        approve(1, "c2", uuid4())
        path2, approval2 = read(2, "c2")
        self.assertNotEqual(path1, path2)
        self.assertEqual(json.loads(path1.read_bytes()), approval1)
        self.assertEqual(json.loads(path2.read_bytes()), approval2)
        with self.store.connect() as conn:
            for name in ("yolo", "sam3", "comparison"):
                result = conn.execute(
                    f"SELECT result FROM hvac.{name}_results WHERE session_id=%s AND frame_id=%s",
                    (session, self.frame),
                ).fetchone()
                self.assertEqual(result["result"], pristine[f"{name}_result"])


if __name__ == "__main__":
    unittest.main()
