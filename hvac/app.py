"""Local Gradio review of raw frames, proposals, and human annotations."""

import argparse
import json
import os
from pathlib import Path
from uuid import uuid4

import gradio as gr
from gradio.processing_utils import save_file_to_cache
from PIL import Image, ImageDraw

from .db import Research, Store
from .media import file_digest, json_bytes
from .models import fake_models, real_models
from .service import Auditor

BOX_BLUE = "#315f93"
BOX_ORANGE = "#a65418"
BOX_GREEN = "#13765b"


def review_theme():
    return gr.themes.Base(
        primary_hue="blue", neutral_hue="slate", font=["Segoe UI", "sans-serif"]
    ).set(
        body_background_fill="#f4f7fb",
        body_background_fill_dark="#101a29",
        body_text_color="#192a3d",
        body_text_color_dark="#eef4ff",
        block_background_fill="#ffffff",
        block_background_fill_dark="#172437",
        block_border_color="#d3deeb",
        block_border_color_dark="#3b506a",
        input_background_fill_dark="#263a53",
        input_background_fill_hover_dark="#304962",
        input_background_fill_focus_dark="#263a53",
        button_primary_background_fill="#315d90",
        button_primary_background_fill_dark="#315d90",
        button_primary_background_fill_hover="#244873",
        button_primary_background_fill_hover_dark="#244873",
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="#ffffff",
        button_secondary_background_fill="#ffffff",
        button_secondary_background_fill_hover="#e9f0f8",
        button_secondary_border_color="#758ba4",
        button_secondary_border_color_hover="#758ba4",
        button_secondary_text_color="#192a3d",
        button_secondary_text_color_hover="#192a3d",
        button_secondary_background_fill_dark="#2b425c",
        button_secondary_background_fill_hover_dark="#355574",
        button_secondary_border_color_dark="#7a92ad",
        button_secondary_border_color_hover_dark="#7a92ad",
        button_secondary_text_color_dark="#ffffff",
        button_secondary_text_color_hover_dark="#ffffff",
    )


def draw_box(draw, box, label, *, color=BOX_BLUE, width=2):
    draw.rectangle(box, outline=color, width=width)
    draw.text(box[:2], label, fill=color, stroke_width=1, stroke_fill="white")


def candidate_box(candidate):
    left, top, right, bottom = candidate["bounds"]
    return left, top, right - 1, bottom - 1


def model_boxes(image, detections, candidates):
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    for detection in detections:
        draw_box(draw, detection["box"], f"YOLO {detection['id']}")
    for candidate in candidates:
        draw_box(draw, candidate_box(candidate), f"SAM 3 {candidate['id']}", color=BOX_ORANGE)
    return annotated


def sam_result_view(image, directory, candidates):
    annotated = image.copy()
    for candidate in candidates:
        bounds = tuple(candidate["bounds"])
        with Image.open(directory / candidate["mask"]["path"]) as mask:
            alpha = mask.crop(bounds).convert("L").point(lambda pixel: pixel * 85 // 255)
            annotated.paste("#769bc8", bounds, alpha)
    draw = ImageDraw.Draw(annotated)
    for candidate in candidates:
        draw_box(draw, candidate_box(candidate), candidate["id"], color=BOX_ORANGE)
    return annotated


def label_view(image, labels, *, highlight=None):
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    for index, label in enumerate(labels):
        if "polygon" in label:
            xs, ys = zip(*label["polygon"], strict=True)
            box = (min(xs), min(ys), max(xs), max(ys))
        else:
            box = candidate_box(label)
        draw_box(
            draw,
            box,
            approved_label_name(label, index),
            color=BOX_GREEN,
            width=5 if index == highlight else 2,
        )
    return annotated


def label_count(labels):
    noun = "label" if len(labels) == 1 else "labels"
    return f"{len(labels)} {noun}"


def approved_label_name(label, index):
    identifier = label.get("candidate", f"Label {index + 1}")
    return f"{identifier} · {label['class'].replace('_', ' ')}"


def draft_labels(text, selected, defect_class, previous_selection):
    labels = json.loads(text)
    if not isinstance(labels, list) or any(not isinstance(item, dict) for item in labels):
        raise ValueError("The label editor must contain a JSON list of labels.")
    selected_ids = set(selected)
    deselected_ids = previous_selection.difference(selected_ids)
    labels = [
        item
        for item in labels
        if not (
            "polygon" not in item
            and isinstance(item.get("candidate"), str)
            and item["candidate"] in deselected_ids
        )
    ]
    existing = {item["candidate"] for item in labels if isinstance(item.get("candidate"), str)}
    labels.extend(
        {"class": defect_class, "candidate": candidate}
        for candidate in selected
        if candidate not in existing
    )
    if not labels:
        raise ValueError("Select a SAM 3 candidate or draw a label.")
    return labels


def build_app(auditor, *, fake):
    store = auditor.store

    def session_choices():
        return [
            (f"{row['session_id']} · {row['status']}", str(row["session_id"]))
            for row in store.sessions()
        ]

    def ingest(source):
        if not source:
            raise gr.Error("Choose a photo or video.")
        try:
            session, error = auditor.ingest(source)
        except (ValueError, OSError) as exc:
            raise gr.Error(str(exc)) from exc
        return gr.Dropdown(choices=session_choices(), value=session), error or "Analysis complete."

    def list_frames(session):
        choices = [row["frame_id"] for row in store.frames(session)] if session else []
        return gr.Dropdown(choices=choices, value=choices[0] if choices else None)

    def load(session, frame):
        if not session or not frame:
            return (
                None,
                None,
                "{}",
                "[]",
                [],
                None,
                None,
                None,
                None,
                "",
                "",
                gr.CheckboxGroup(choices=[], value=[]),
                None,
                "",
                None,
                "",
                gr.Radio(choices=[], visible=False),
                gr.CheckboxGroup(choices=[], value=[], visible=False),
                None,
                None,
                gr.Group(visible=False),
                gr.Group(visible=True),
            )
        row, latest, approval = store.snapshot(session, frame)
        snapshot = auditor.annotation(row, approval)
        revision = latest["revision"] if latest else 0
        directory = auditor.directory(session)
        evidence = row["evidence"]
        labels = snapshot["annotations"] if snapshot is not None else []
        decision = latest["decision"]["outcome"] if latest else "pending"
        review_status = {
            "pending": "Pending review",
            "labels": f"Approved · {label_count(labels)}",
            "no_defect": "Approved · no defect",
            "reject_suggestions": "Suggestions rejected",
            "unassessable": "Marked unassessable",
        }[decision]
        proposals = {
            "review_revision": revision,
            "last_decision": decision,
            "yolo": row["yolo_result"],
            "sam3": row["sam3_result"],
            "comparison": row["comparison_result"],
        }
        previous_selection = [
            label["candidate"]
            for label in labels
            if "candidate" in label and "polygon" not in label
        ]
        download = None
        ready_json = None
        try:
            if snapshot is not None:
                data = json_bytes(snapshot)
                ready_json = data.decode("utf-8")
                annotation_path = auditor.approval_download(snapshot, data)
                download = save_file_to_cache(annotation_path, download_file.GRADIO_CACHE)
        except OSError as exc:
            proposals["download_status"] = f"Approval retained. File repair failed: {exc}"
            review_status = proposals["download_status"]
            download = None
        detections = row["yolo_result"]["detections"]
        candidates = row["sam3_result"]["candidates"]
        raw_path = directory / evidence["raw"]["path"]
        if file_digest(raw_path) != evidence["raw"]["sha256"]:
            raise gr.Error("The saved image checksum changed. Reload the original evidence.")
        state = (
            session,
            frame,
            revision,
            str(uuid4()),
            frozenset(previous_selection),
            {
                "raw_path": raw_path,
                "approved_labels": labels,
                "detections": detections,
                "candidates": candidates,
                "comparison": row["comparison_result"],
                "input_sha256": evidence["input_sha256"],
            },
        )
        with Image.open(raw_path) as original:
            yolo_image = model_boxes(original, detections, [])
            sam_image = sam_result_view(original, directory, candidates)
            combined = label_view(original, labels)
        combined_status = "Select labels and click **Combine** to preview them."
        if latest:
            combined_status = f"{review_status} · revision {revision}"
        choices = [
            (
                f"{candidate['id']} · {candidate['phrase']} ({candidate['score']:.2f})",
                candidate["id"],
            )
            for candidate in candidates
        ]
        selection = previous_selection
        if not latest and row["sam3_result"].get("mode") == "recorded_inference":
            selection = [
                candidate["id"]
                for candidate in candidates
                if candidate["phrase"] == "exposed copper pipe"
            ]
        approved_choices = [("All approved labels", "all")]
        approved_choices.extend(
            (approved_label_name(label, index), str(index)) for index, label in enumerate(labels)
        )
        return (
            save_file_to_cache(raw_path, raw.GRADIO_CACHE),
            combined,
            json.dumps(proposals, indent=2),
            json.dumps(labels, indent=2),
            [],
            state,
            download,
            yolo_image,
            sam_image,
            f"YOLO · {len(detections)} boxes"
            if row["yolo_result"]["status"] == "ok"
            else "YOLO · analysis failed",
            f"SAM 3 · {len(candidates)} regions"
            if row["sam3_result"]["status"] == "ok"
            else "SAM 3 · analysis failed",
            gr.CheckboxGroup(choices=choices, value=selection),
            None,
            review_status,
            ready_json,
            combined_status,
            gr.Radio(choices=approved_choices, value="all", visible=bool(labels)),
            gr.CheckboxGroup(
                choices=choices,
                value=[candidate["id"] for candidate in candidates],
                visible=bool(candidates),
            ),
            json.dumps(row["yolo_result"], indent=2),
            json.dumps(row["sam3_result"], indent=2),
            gr.Group(visible=False),
            gr.Group(visible=True),
        )

    def ensure_frame(session, frame, state):
        if not state or tuple(state[:2]) != (session, frame):
            raise gr.Error("Click Reload frame before reviewing.")

    def show_preview(session, frame, state, labels=None):
        data = state[5]
        detections, candidates = data["detections"], data["candidates"]
        if labels is not None:
            ids = {label["candidate"] for label in labels if "candidate" in label}
            candidates = [item for item in candidates if item["id"] in ids]
        candidate_ids = {item["id"] for item in candidates}
        groups = {item["id"]: [] for item in detections}
        for match in data["comparison"]["candidates"]:
            if match["candidate_id"] in candidate_ids:
                groups.setdefault(match["matched_detection_id"], []).append(match)
        grouped = [
            {"yolo_id": detection_id, "sam3_matches": matches}
            for detection_id, matches in groups.items()
        ]
        summary = [
            f"**{group['yolo_id'] or 'SAM 3 only'}** · "
            + (", ".join(match["candidate_id"] for match in group["sam3_matches"]) or "YOLO only")
            for group in grouped
        ]
        payload = {
            "session_id": session,
            "frame_id": frame,
            "input_sha256": data["input_sha256"],
            "view": "all_models" if labels is None else "selected_labels",
            "yolo": detections,
            "sam3": candidates,
            "groups": grouped,
            "draft_annotations": labels,
        }
        with Image.open(data["raw_path"]) as original:
            image = model_boxes(original, detections, candidates)
            if labels:
                image = label_view(image, [label for label in labels if "polygon" in label])
        return (
            image,
            "### Grouped labels\n" + ("\n\n".join(summary) or "No grouped detections."),
            json.dumps(payload, indent=2),
            gr.Group(visible=True),
            gr.Group(visible=False),
            gr.Tabs(selected="combined"),
        )

    def combine(session, frame, state, text, selected, defect_class):
        ensure_frame(session, frame, state)
        try:
            draft = draft_labels(text, selected, defect_class, state[4])
            with store.connect() as conn:
                row = store.frame(conn, session, frame)
            labels = auditor.validate_labels(row, draft)
            return show_preview(session, frame, state, labels)
        except (ValueError, TypeError, OSError) as exc:
            raise gr.Error(str(exc)) from exc

    def show_sam3_labels(session, frame, state, selection):
        ensure_frame(session, frame, state)
        data = state[5]
        candidates = data["candidates"]
        selected = set(selection)
        visible = [candidate for candidate in candidates if candidate["id"] in selected]
        with Image.open(data["raw_path"]) as original:
            image = sam_result_view(original, auditor.directory(session), visible)
        return image, f"SAM 3 · {len(visible)} of {len(candidates)} regions shown"

    def set_sam3_labels(session, frame, state, *, select_all):
        ensure_frame(session, frame, state)
        selection = [candidate["id"] for candidate in state[5]["candidates"]] if select_all else []
        image, caption = show_sam3_labels(session, frame, state, selection)
        return image, caption, gr.CheckboxGroup(value=selection)

    def combine_all(session, frame, state):
        ensure_frame(session, frame, state)
        return show_preview(session, frame, state)

    def highlight_approved_label(session, frame, state, selection):
        if selection is None:
            return gr.skip(), gr.skip()
        ensure_frame(session, frame, state)
        data = state[5]
        raw_path, approved_labels = data["raw_path"], data["approved_labels"]
        caption = f"Approved boxes · revision {state[2]}"
        highlight = selection != "all"
        index = None
        if highlight:
            try:
                index = int(selection)
                if not 0 <= index < len(approved_labels):
                    raise IndexError
                label = approved_labels[index]
            except (TypeError, ValueError, IndexError) as exc:
                raise gr.Error("Choose an approved label from this frame.") from exc
            caption = f"Approved label · {approved_label_name(label, index)}"
        with Image.open(raw_path) as original:
            return label_view(original, approved_labels, highlight=index), caption

    def review(session, frame, state, outcome, text, selected, defect_class):
        ensure_frame(session, frame, state)
        try:
            labels = (
                draft_labels(text, selected, defect_class, state[4]) if outcome == "labels" else []
            )
            auditor.review(
                session,
                frame,
                state[2],
                state[3],
                "local-review",
                outcome,
                labels,
                image_hash=state[5]["input_sha256"],
                sync=False,
            )
        except (ValueError, TypeError, OSError) as exc:
            raise gr.Error(str(exc)) from exc
        return load(session, frame)

    def point(raw_value, vertices, event: gr.SelectData):
        if not raw_value or not isinstance(event.index, (tuple, list)):
            return vertices, None
        vertices = [*vertices, list(event.index)]
        with Image.open(raw_value) as source:
            preview = source.copy()
        draw = ImageDraw.Draw(preview)
        points = [tuple(vertex) for vertex in vertices]
        if len(points) > 2:
            draw.polygon(points, outline="yellow", width=2)
        elif len(points) == 2:
            draw.line(points, fill="yellow", width=2)
        for x, y in points:
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill="yellow")
        return vertices, preview

    def append_outline(text, vertices, defect):
        if len(vertices) < 3:
            raise gr.Error("Click at least three vertices on the raw frame.")
        try:
            labels = json.loads(text)
            if not isinstance(labels, list):
                raise ValueError("Expected a list.")
        except ValueError as exc:
            raise gr.Error("The label editor must contain a JSON list.") from exc
        labels.append({"class": defect, "polygon": vertices})
        return json.dumps(labels, indent=2), [], None

    def export(session, training):
        if not session:
            raise gr.Error("Select a session.")
        return save_file_to_cache(auditor.export(session, training=training), archive.GRADIO_CACHE)

    title = "HVAC pipe-insulation review"
    start_sessions = session_choices()
    result_image = {
        "format": "png",
        "interactive": False,
        "height": "min(55vh, 640px)",
        "buttons": ["fullscreen", "download"],
    }
    with gr.Blocks(title=title, fill_width=True) as app:
        gr.Markdown(f"# {title}")
        if fake:
            gr.Markdown(
                "**FAKE MODEL MODE.** Proposals are synthetic and cannot validate detection performance."
            )
        with gr.Accordion("Analyze media", open=not start_sessions):
            with gr.Row():
                source = gr.File(
                    label="Photo or video",
                    type="filepath",
                    file_types=[".jpg", ".jpeg", ".png", ".webp", ".mp4", ".mov"],
                )
                process = gr.Button("Analyze media", variant="primary")
            status = gr.Textbox(label="Intake status", interactive=False)
        with gr.Row(equal_height=True):
            session = gr.Dropdown(label="Session", choices=start_sessions, scale=3)
            frame = gr.Dropdown(label="Source frame", scale=2)
            reload = gr.Button("Reload frame", size="sm", scale=1)
        with gr.Row():
            candidates = gr.CheckboxGroup(label="Labels to approve", scale=3)
            defect = gr.Dropdown(
                ["hole", "open_insulation"], value="open_insulation", label="Defect class"
            )
        with gr.Row():
            combine_button = gr.Button("Combine")
            combine_all_button = gr.Button("Combine All")
            approve = gr.Button("Approve labels", variant="primary")
        with gr.Tabs(selected="raw", overflow_behavior="wrap") as result_tabs:
            with gr.Tab("Raw image", id="raw"):
                raw = gr.Image(
                    label="Original frame",
                    alt_text="Full unannotated original frame.",
                    type="filepath",
                    **result_image,
                )
                with gr.Accordion("Draw a label", open=False):
                    gr.Markdown("Click vertices on the original frame, then add the outline.")
                    preview = gr.Image(label="Draft outline", interactive=False)
                    with gr.Row():
                        add = gr.Button("Add outline to labels")
                        clear = gr.Button("Clear draft outline")
            with gr.Tab("YOLO", id="yolo"):
                yolo_count = gr.Markdown()
                yolo_view = gr.Image(
                    label="YOLO boxes", alt_text="Full frame with YOLO detections.", **result_image
                )
                with gr.Accordion("See YOLO JSON", open=False):
                    yolo_json = gr.Code(
                        label="YOLO result JSON", language="json", interactive=False
                    )
            with gr.Tab("SAM 3", id="sam3"):
                sam_count = gr.Markdown()
                with gr.Row():
                    sam_select_all = gr.Button("Select all", size="sm")
                    sam_select_none = gr.Button("Select none", size="sm")
                sam_filter = gr.CheckboxGroup(label="Visible SAM 3 labels", visible=False)
                sam_view = gr.Image(
                    label="SAM 3 boxes and masks",
                    alt_text="Full frame with SAM 3 regions.",
                    **result_image,
                )
                with gr.Accordion("See SAM 3 JSON", open=False):
                    sam_json = gr.Code(
                        label="SAM 3 result JSON", language="json", interactive=False
                    )
            with gr.Tab("Combined", id="combined"):
                with gr.Group(visible=False) as combined_preview:
                    with gr.Row():
                        gr.Markdown("### Combined preview")
                        back_to_approval = gr.Button("See saved approval", size="sm")
                    with gr.Row():
                        preview_photo = gr.Image(
                            label="Combined preview photo",
                            alt_text="Full frame with blue YOLO boxes and orange SAM 3 boxes.",
                            scale=4,
                            **result_image,
                        )
                        with gr.Column(scale=1, min_width=200):
                            gr.Markdown("YOLO · blue\n\nSAM 3 · orange")
                            groups = gr.Markdown()
                    with gr.Accordion("See preview JSON", open=False):
                        combined_json = gr.Code(
                            label="Combined preview JSON", language="json", interactive=False
                        )
                with gr.Group() as committed_view:
                    combined_caption = gr.Markdown()
                    approved_filter = gr.Radio(label="Highlight approved label", visible=False)
                    overlay = gr.Image(
                        label="Approved photo",
                        alt_text="Full frame with green boxes for the saved approval.",
                        **result_image,
                    )
                    with gr.Accordion("See JSON", open=False):
                        saved_json = gr.Code(
                            label="Approved annotation JSON", language="json", interactive=False
                        )
                        download_file = gr.File(label="Download approved JSON", interactive=False)
        with gr.Accordion("More review actions", open=False):
            with gr.Row():
                no_defect = gr.Button("No defect")
                reject = gr.Button("Reject suggestions")
                unassessable = gr.Button("Unassessable")
        with gr.Accordion("Technical details", open=False):
            gr.Markdown(
                "Approved annotations are stored in `hvac.approved_hvac_frame_annotations.annotations` as JSONB."
            )
            labels = gr.Code(
                label="Edit labels as JSON", language="json", value="[]", interactive=True
            )
            proposals = gr.Code(
                label="Machine evidence and review status", language="json", interactive=False
            )
            with gr.Row():
                export_evidence = gr.Button("Export session evidence")
                export_training = gr.Button("Export approved training cases")
            archive = gr.File(label="Session archive", interactive=False)
        approval_status = gr.Markdown()
        state = gr.State()
        vertices = gr.State([])
        loaded = [
            raw,
            overlay,
            proposals,
            labels,
            vertices,
            state,
            download_file,
            yolo_view,
            sam_view,
            yolo_count,
            sam_count,
            candidates,
            preview,
            approval_status,
            saved_json,
            combined_caption,
            approved_filter,
            sam_filter,
            yolo_json,
            sam_json,
            combined_preview,
            committed_view,
        ]
        intake = process.click(
            ingest, source, [session, status], api_name="analyze", concurrency_id="hvac_models"
        )
        session_events = (
            app.load(list_frames, session, frame, api_visibility="private"),
            session.input(list_frames, session, frame, api_name="frames"),
            intake.success(list_frames, session, frame, api_visibility="private"),
        )
        for event in session_events:
            event.success(load, [session, frame], loaded, api_visibility="private")
        frame.input(load, [session, frame], loaded, api_name="load_frame")
        reload.click(load, [session, frame], loaded, api_name="reload_frame")
        raw.select(point, [raw, vertices], [vertices, preview], api_visibility="private")
        add.click(
            append_outline,
            [labels, vertices, defect],
            [labels, vertices, preview],
            api_visibility="private",
        )
        clear.click(lambda: ([], None), outputs=[vertices, preview], api_visibility="private")

        review_inputs = [session, frame, state, labels, candidates, defect]

        def show_combined():
            return gr.Tabs(selected="combined")

        preview_outputs = [
            preview_photo,
            groups,
            combined_json,
            combined_preview,
            committed_view,
            result_tabs,
        ]
        combine_button.click(
            combine,
            review_inputs,
            preview_outputs,
            api_name="combine",
        )
        combine_all_button.click(
            combine_all,
            [session, frame, state],
            preview_outputs,
            api_name="combine_all",
        )
        back_to_approval.click(
            lambda: (gr.Group(visible=False), gr.Group(visible=True)),
            outputs=[combined_preview, committed_view],
            api_visibility="private",
        )
        sam_filter.input(
            show_sam3_labels,
            [session, frame, state, sam_filter],
            [sam_view, sam_count],
            api_name="show_sam3_labels",
            concurrency_id="sam3_visibility",
            trigger_mode="always_last",
        )
        sam_select_all.click(
            lambda session, frame, state: set_sam3_labels(session, frame, state, select_all=True),
            [session, frame, state],
            [sam_view, sam_count, sam_filter],
            api_name="sam3_select_all",
            concurrency_id="sam3_visibility",
        )
        sam_select_none.click(
            lambda session, frame, state: set_sam3_labels(session, frame, state, select_all=False),
            [session, frame, state],
            [sam_view, sam_count, sam_filter],
            api_name="sam3_select_none",
            concurrency_id="sam3_visibility",
        )
        approved_filter.input(
            highlight_approved_label,
            [session, frame, state, approved_filter],
            [overlay, combined_caption],
            api_name="highlight_approved_label",
        )

        def review_callback(outcome):
            def callback(session, frame, state, labels, selected, defect_class):
                return review(session, frame, state, outcome, labels, selected, defect_class)

            return callback

        for button, outcome in (
            (approve, "labels"),
            (no_defect, "no_defect"),
            (reject, "reject_suggestions"),
            (unassessable, "unassessable"),
        ):
            decision_event = button.click(
                review_callback(outcome),
                review_inputs,
                loaded,
                api_name=outcome,
                trigger_mode="once",
            )
            if outcome in {"labels", "no_defect"}:
                decision_event.success(show_combined, outputs=result_tabs, api_visibility="private")
        export_evidence.click(
            lambda session: export(session, False), session, archive, api_name="evidence"
        )
        export_training.click(
            lambda session: export(session, True), session, archive, api_name="training"
        )
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--init-db", action="store_true", help="Initialize a dedicated HVAC database and exit."
    )
    parser.add_argument(
        "--fake-models", action="store_true", help="Use synthetic proposals for verification."
    )
    parser.add_argument("--data-root", type=Path, default=os.getenv("HVAC_DATA_ROOT"))
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--yolo-weights", type=Path)
    parser.add_argument("--sam-revision")
    args = parser.parse_args()
    dsn = os.getenv("HVAC_DATABASE_URL")
    if not dsn:
        parser.error("Set HVAC_DATABASE_URL to a dedicated HVAC PostgreSQL database.")
    store = Store(dsn)
    research = Research(os.getenv("HVAC_RESEARCH_DATABASE_URL") or dsn)
    if args.init_db:
        store.initialize()
        research.initialize()
        return
    if args.data_root is None:
        parser.error("Set HVAC_DATA_ROOT to a private directory outside Git.")
    root = args.data_root.resolve()
    if any((parent / ".git").exists() for parent in (root, *root.parents)):
        parser.error("The data root must be outside Git.")
    store.check()
    if args.fake_models:
        models = fake_models()
    elif args.yolo_weights and args.sam_revision:
        weights = args.yolo_weights.resolve()
        if any((parent / ".git").exists() for parent in weights.parents):
            parser.error("YOLO weights must be outside Git.")
        models = real_models(weights, args.sam_revision, args.device)
    else:
        parser.error("Use --fake-models or provide --yolo-weights and --sam-revision.")
    auditor = Auditor(store, root, models, research=research)
    build_app(auditor, fake=args.fake_models).queue().launch(
        server_name="127.0.0.1",
        server_port=args.port,
        share=False,
        max_file_size="200mb",
        theme=review_theme(),
    )
