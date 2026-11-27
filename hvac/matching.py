"""Compare source-pixel masks with half-open defect boxes."""

import math
from collections import Counter


def compare(candidates, detections, coverage):
    """Use geometric matches as review cues. Geometry cannot verify pipe identity."""
    box_candidate_counts = Counter(
        detection_id
        for overlaps in coverage.values()
        for detection_id, pixels in overlaps.items()
        if pixels
    )
    comparisons = []
    for candidate in candidates:
        overlaps = coverage[candidate["id"]]
        metrics = []
        for detection in detections:
            pixels = overlaps[detection["id"]]
            area = candidate["area"]
            if pixels == 0:
                status = "possible_miss"
            elif box_candidate_counts[detection["id"]] > 1:
                status = "multiple_candidates_review"
            elif pixels * 5 < area * 4:
                status = "partial_match_review"
            else:
                status = "same_defect_and_pipe_confirmation_required"
            metrics.append(
                {
                    "detection_id": detection["id"],
                    "coverage": pixels / area,
                    "intersection_pixels": pixels,
                    "status": status,
                }
            )
        best = max(metrics, key=lambda metric: metric["intersection_pixels"], default=None)
        if best and not best["intersection_pixels"]:
            best = None
        status = best["status"] if best else "possible_miss"
        if sum(metric["intersection_pixels"] > 0 for metric in metrics) > 1:
            status = "conflicting_boxes_review"
        comparisons.append(
            {
                "candidate_id": candidate["id"],
                "status": status,
                "matched_detection_id": best["detection_id"] if best else None,
                "coverage": best["coverage"] if best else 0,
                "boxes": metrics,
            }
        )
    return comparisons


def mask_overlaps(mask, detections, bounds=None):
    """Use included pixel centers in a half-open box, clipped to the frame."""
    height, width = mask.shape
    xmin, ymin, xmax, ymax = bounds or (0, 0, width, height)
    overlaps = {}
    for detection in detections:
        left, top, right, bottom = detection["box"]
        x0, x1 = (max(xmin, min(xmax, math.ceil(x - 0.5))) for x in (left, right))
        y0, y1 = (max(ymin, min(ymax, math.ceil(y - 0.5))) for y in (top, bottom))
        overlaps[detection["id"]] = int(mask[y0:y1, x0:x1].sum())
    return overlaps
