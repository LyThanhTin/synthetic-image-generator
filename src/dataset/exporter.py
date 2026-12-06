"""Write aligned RGB, metric depth, instance masks, boxes and COCO annotations."""
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw


def linearize_depth(depth_buffer, near, far):
    """Convert OpenGL [0,1] depth-buffer values to positive view-space distance."""
    depth_buffer = np.asarray(depth_buffer, dtype=np.float32)
    z_ndc = depth_buffer * 2.0 - 1.0
    denom = far + near - z_ndc * (far - near)
    distance = (2.0 * near * far) / np.maximum(denom, 1e-8)
    distance[depth_buffer >= 1.0 - 1e-7] = 0.0  # background is zero
    return distance.astype(np.float32)


def _mask_annotation(mask, instance_id, category_id):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in contours:
        if len(contour) >= 3:
            polygon = contour.reshape(-1, 2).astype(float).flatten().tolist()
            if len(polygon) >= 6:
                polygons.append(polygon)
    return {
        "id": int(instance_id), "category_id": int(category_id),
        "bbox": [x0, y0, x1 - x0 + 1, y1 - y0 + 1],
        "area": int(mask.sum()), "segmentation": polygons,
        "iscrowd": 0,
    }



def _write_yolo_labels(path, annotations, width, height, class_index=None):
    if class_index is None:
        ids = sorted({int(a["category_id"]) for a in annotations})
        class_index = {cid: i for i, cid in enumerate(ids)}
    rows = []
    for ann in annotations:
        x, y, bw, bh = ann["bbox"]
        rows.append(f'{class_index[int(ann["category_id"])]} {(x+bw/2)/width:.8f} {(y+bh/2)/height:.8f} {bw/width:.8f} {bh/height:.8f}')
    Path(path).write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")


def _bbox_iou(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax+aw, bx+bw), min(ay+ah, by+bh)
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    union = aw*ah + bw*bh - inter
    return inter / union if union else 0.0


def validate_sample(rgb, instance_ids, depth, coco):
    h, w = rgb.shape[:2]
    checks = {
        "rgb_shape_valid": rgb.ndim == 3 and rgb.shape[2] == 3,
        "instance_shape_matches": instance_ids.shape == (h, w),
        "depth_shape_matches": depth.shape == (h, w),
        "depth_finite": bool(np.isfinite(depth).all()),
        "depth_nonnegative": bool((depth >= 0).all()),
        "annotation_boxes_in_bounds": True,
        "annotation_masks_match_ids": True,
    }
    for ann in coco.get("annotations", []):
        x, y, bw, bh = ann["bbox"]
        if x < 0 or y < 0 or x+bw > w or y+bh > h:
            checks["annotation_boxes_in_bounds"] = False
        if not np.any(instance_ids == int(ann.get("instance_id", -1))):
            checks["annotation_masks_match_ids"] = False
    return {"passed": all(checks.values()), "checks": checks}


def _bbox_overlap_statistics(annotations):
    result = []
    for i, ann in enumerate(annotations):
        overlaps = []
        for j, other in enumerate(annotations):
            if i != j:
                iou = _bbox_iou(ann["bbox"], other["bbox"])
                if iou > 0:
                    overlaps.append({"instance_id": int(other["instance_id"]), "bbox_iou": round(iou, 6)})
        x, y, bw, bh = ann["bbox"]
        result.append({"instance_id": int(ann["instance_id"]), "visible_pixels": int(ann["area"]),
                       "bbox_area": int(bw*bh), "bbox_fill_ratio": round(float(ann["area"])/max(1,bw*bh),6),
                       "overlapping_bboxes": overlaps})
    return result


# RGB colors used only for human-readable visualizations; ground-truth IDs remain unchanged.
_INSTANCE_PALETTE = [
    (255, 70, 70),    # Red
    (70, 220, 100),   # Green
    (70, 120, 255),   # Blue
    (255, 200, 50),   # Yellow
    (200, 80, 255),   # Purple
    (50, 220, 220),   # Cyan
    (255, 140, 60),   # Orange
    (180, 180, 255), # Light purple
]


def _instance_color(instance_id, ordered_ids):
    """Return a stable display color for an instance ID within one sample."""
    index = ordered_ids.index(int(instance_id))
    return _INSTANCE_PALETTE[index % len(_INSTANCE_PALETTE)]


def _write_visualizations(output_dir, sample_name, rgb, instance_ids, depth_m,
                          annotations, objects_by_id):
    """Write human-readable previews without modifying any training ground truth."""
    vis_dir = Path(output_dir) / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    visible_ids = sorted(int(value) for value in np.unique(instance_ids) if value != 0)

    # 1) Colorized instance-ID map: black background, one display color per instance.
    id_rgb = np.zeros((*instance_ids.shape, 3), dtype=np.uint8)
    for instance_id in visible_ids:
        id_rgb[instance_ids == instance_id] = _instance_color(instance_id, visible_ids)
    Image.fromarray(id_rgb, mode="RGB").save(
        vis_dir / f"{sample_name}_instance_ids.png"
    )

    # 2) Combined mask overlay: blend colored instance regions over the RGB image.
    overlay = rgb.astype(np.float32).copy()
    alpha = 0.48
    for instance_id in visible_ids:
        color = np.asarray(_instance_color(instance_id, visible_ids), dtype=np.float32)
        selected = instance_ids == instance_id
        overlay[selected] = (1.0 - alpha) * overlay[selected] + alpha * color
    Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8), mode="RGB").save(
        vis_dir / f"{sample_name}_masks.png"
    )

    # 3) RGB image with bounding boxes and class/instance labels.
    bbox_image = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(bbox_image)
    for ann in annotations:
        instance_id = int(ann["instance_id"])
        x, y, box_w, box_h = [int(v) for v in ann["bbox"]]
        color = _instance_color(instance_id, visible_ids)
        obj = objects_by_id.get(instance_id)
        class_name = (
            str(obj.metadata.get("category_name", obj.name))
            if obj is not None else "object"
        )
        label = f"{class_name} | ID {instance_id}"
        # COCO boxes use width/height; draw's second corner is inclusive.
        draw.rectangle(
            [x, y, x + max(0, box_w - 1), y + max(0, box_h - 1)],
            outline=color,
            width=max(2, round(min(rgb.shape[:2]) / 240)),
        )
        text_box = draw.textbbox((x, y), label)
        text_h = text_box[3] - text_box[1]
        label_top = max(0, y - text_h - 4)
        draw.rectangle(
            [x, label_top, x + (text_box[2] - text_box[0]) + 4, label_top + text_h + 4],
            fill=color,
        )
        draw.text((x + 2, label_top + 2), label, fill=(0, 0, 0))
    bbox_image.save(vis_dir / f"{sample_name}_bbox.png")

    # 4) Colorized metric-depth preview. The .npy file remains the metric source of truth.
    valid = np.isfinite(depth_m) & (depth_m > 0)
    depth_rgb = np.zeros((*depth_m.shape, 3), dtype=np.uint8)
    if np.any(valid):
        lo, hi = np.percentile(depth_m[valid], [1, 99])
        if hi <= lo:
            hi = lo + 1e-6
        normalized = np.zeros(depth_m.shape, dtype=np.uint8)
        normalized[valid] = np.clip(
            (depth_m[valid] - lo) / (hi - lo) * 255, 0, 255
        ).astype(np.uint8)
        # OpenCV returns BGR; convert to RGB before saving with Pillow.
        depth_bgr = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
        depth_rgb = cv2.cvtColor(depth_bgr, cv2.COLOR_BGR2RGB)
        depth_rgb[~valid] = 0
    Image.fromarray(depth_rgb, mode="RGB").save(
        vis_dir / f"{sample_name}_depth.png"
    )


def export_sample(output_dir, sample_name, scene, rgb, instance_ids, depth, near, far, image_id=1):
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    rgb = np.asarray(rgb, dtype=np.uint8)
    instance_ids = np.asarray(instance_ids, dtype=np.uint32)
    depth_m = linearize_depth(depth, near, far)
    h, w = rgb.shape[:2]
    if instance_ids.shape != (h, w) or depth.shape != (h, w):
        raise ValueError("RGB, instance-ID and depth outputs must have matching dimensions")

    Image.fromarray(rgb, mode="RGB").save(output_dir / f"{sample_name}.png")
    np.save(output_dir / f"{sample_name}_depth.npy", depth_m)
    valid = depth_m > 0
    depth_preview = np.zeros((h, w), dtype=np.uint16)
    if np.any(valid):
        lo, hi = np.percentile(depth_m[valid], [1, 99])
        if hi <= lo: hi = lo + 1e-6
        depth_preview[valid] = np.clip((depth_m[valid] - lo) / (hi - lo) * 65535, 0, 65535).astype(np.uint16)
    cv2.imwrite(str(output_dir / f"{sample_name}_depth.png"), depth_preview)
    # Pillow's PNG writer does not support uint32 ("I") PNG output.
    # Instance IDs are categorical labels, so store them losslessly as 16-bit PNG.
    # Keep the full-width uint32 array in memory for annotation generation.
    if instance_ids.size and int(instance_ids.max()) > np.iinfo(np.uint16).max:
        raise ValueError("PNG instance-ID export supports IDs up to 65535; use smaller instance IDs.")
    Image.fromarray(instance_ids.astype(np.uint16)).save(
        output_dir / f"{sample_name}_instance_ids.png"
    )

    annotations = []
    objects_by_id = {int(o.instance_id): o for o in scene.visible_objects()}
    for instance_id, obj in objects_by_id.items():
        mask = instance_ids == instance_id
        if not np.any(mask):
            continue
        Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(output_dir / f"{sample_name}_mask_{instance_id:04d}.png")
        ann = _mask_annotation(mask, instance_id, obj.category_id)
        if ann:
            ann["id"] = len(annotations) + 1
            ann["instance_id"] = instance_id
            annotations.append(ann)

    _write_visualizations(
        output_dir, sample_name, rgb, instance_ids, depth_m, annotations, objects_by_id
    )

    _write_yolo_labels(output_dir / f"{sample_name}.txt", annotations, w, h)
    quality = validate_sample(rgb, instance_ids, depth_m, {
        "annotations": [dict(a, instance_id=a.get("instance_id", -1)) for a in annotations]
    })
    stats = {
        "sample": sample_name,
        "visible_instances": len(annotations),
        "total_instances_in_scene": len(scene.visible_objects()),
        "background_pixels": int(np.count_nonzero(instance_ids == 0)),
        "foreground_pixels": int(np.count_nonzero(instance_ids != 0)),
        "depth_valid_pixels": int(np.count_nonzero(depth_m > 0)),
        "bbox_overlap_proxy": _bbox_overlap_statistics(annotations),
        "occlusion_note": "Bounding-box overlap is only a coarse occlusion-risk proxy; it is not a pixel-accurate occlusion ratio.",
        "validation": quality,
    }
    (output_dir / f"{sample_name}_quality.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    if not quality["passed"]:
        raise ValueError(f"Generated sample failed validation: {quality['checks']}")

    category_names = {}
    for obj in scene.objects:
        category_names.setdefault(int(obj.category_id), str(obj.metadata.get("category_name", Path(obj.model_path).stem)))
    categories = sorted(category_names.items())
    coco = {
        "images": [{"id": int(image_id), "file_name": f"{sample_name}.png", "width": w, "height": h}],
        "annotations": [dict(a, image_id=int(image_id)) for a in annotations],
        "categories": [{"id": cid, "name": name, "supercategory": "object"} for cid, name in categories],
    }
    (output_dir / f"{sample_name}_coco.json").write_text(json.dumps(coco, indent=2), encoding="utf-8")
    metadata = {
        "scene": scene.name, "seed": scene.seed, "image": f"{sample_name}.png",
        "depth_file": f"{sample_name}_depth.npy", "depth_units": "camera-space distance (same units as model coordinates)",
        "instance_id_file": f"{sample_name}_instance_ids.png", "width": w, "height": h,
        "objects": [{"instance_id": int(o.instance_id), "name": o.name, "category_id": int(o.category_id),
                     "model": o.model_path, "position": list(o.transform.position),
                     "rotation": list(o.transform.rotation), "scale": list(o.transform.scale),
                     "visible_in_image": bool(np.any(instance_ids == o.instance_id))}
                    for o in scene.objects],
        "camera": scene.camera,
    }
    (output_dir / f"{sample_name}_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return coco
