"""Write machine-readable evaluation outputs and a Vietnamese baseline report."""

import csv
from pathlib import Path

from src.evaluation_io import write_json
from src.evaluation_metrics import LOCALIZATION_MIN_IOU


ERROR_LABELS = {
    "duplicate_detection": "Duplicate detection",
    "classification_error": "Classification error",
    "localization_error": "Localization error",
    "false_detection": "False detection",
    "missing_object": "Missing object",
}


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _number(value: float | None) -> str:
    return f"{value:.4f}" if value is not None else "—"


def render_report(metrics: dict, classes: list[dict], diagnostics: dict) -> str:
    """Explain the run, metrics, diagnostic rules and calibration implications."""
    config, micro, macro = metrics["configuration"], metrics["micro"], metrics["macro"]
    run = config["inference"]
    threshold = config["iou_threshold"]
    excluded = ', '.join(config["bdd_classes_out_of_scope"])
    confidence_floor = run.get("confidence_threshold", "không rõ")
    confidence_source = config["confidence_source"] or "Không có tệp confidence"
    ap_note = []
    if config["ap50_unavailable_reason"]:
        reason = "thiếu `predictions.csv`" if not config["confidence_source"] else "tập không có lớp nào có GT"
        ap_note.append(f"- AP50 và mAP50 không khả dụng vì {reason}.")
    lines = [
        "# Bước 3 — Báo cáo Evaluation baseline",
        "",
        "## Cấu hình và dữ liệu",
        "",
        f"- Prediction lấy từ `{config['prediction_run']}` và Ground Truth lấy từ `{config['annotation_json']}`.",
        f"- Ảnh nguồn lấy từ `{config['source_images']}`.",
        f"- Checkpoint `{run.get('weights', 'không rõ')}`, taxonomy {run['taxonomy_version']}, "
        f"thiết bị `{run.get('device', 'không rõ')}`, `imgsz={run.get('imgsz', 'không rõ')}`, "
        f"`batch={run.get('batch', 'không rõ')}`, `conf={confidence_floor}`.",
        f"- Matching cùng lớp, one-to-one tại IoU ≥ {threshold:g}. "
        "Ưu tiên confidence giảm dần, dùng thứ tự nhãn khi bằng điểm hoặc thiếu file confidence.",
        "- AP50 dùng IoU cố định 0.5 và lấy trung bình precision nội suy tại 101 mức recall. "
        "Thứ tự tên ảnh và thứ tự nhãn dùng để xử lý các confidence bằng nhau.",
        f"- Nguồn confidence — `{confidence_source}`.",
        f"- Đã đánh giá **{metrics['total_images']} ảnh**. "
        f"{metrics['images_without_ground_truth_boxes']} ảnh có GT hợp lệ nhưng rỗng trong phạm vi 8 lớp. "
        f"{metrics['images_without_predictions']} ảnh có file prediction rỗng.",
        f"- Bỏ qua nhãn ngoài phạm vi ({excluded}) và các annotation `lane`/`drivable area` dạng hình học khác.",
        *ap_note,
        "",
        "## Kết quả tổng thể",
        "",
        "| Ground Truth | Prediction | TP | FP | FN | Precision micro | Recall micro | F1 micro | Mean IoU TP | mAP50 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| {micro['ground_truth_boxes']} | {micro['predicted_boxes']} | {micro['tp']} | {micro['fp']} | {micro['fn']} | "
        f"{_number(micro['precision'])} | {_number(micro['recall'])} | {_number(micro['f1'])} | "
        f"{_number(micro['mean_tp_iou'])} | {_number(metrics['map50'])} |",
        "",
        f"Micro gộp các bbox của cả tập trước khi tính. Macro lấy trung bình đều trên "
        f"{metrics['classes_with_ground_truth']} lớp có GT, với precision {_number(macro['precision'])}, "
        f"recall {_number(macro['recall'])} và F1 {_number(macro['f1'])}. mAP50 cũng dùng các lớp có GT. "
        "Precision, recall và F1 có mẫu số bằng 0 được ghi là 0. Mean IoU khi thiếu TP và AP50 khi thiếu GT "
        "hoặc confidence được ghi `—`.",
        "",
        "## Phân bố và chỉ số theo lớp",
        "",
        "| Lớp | GT | Prediction | TP | FP | FN | Precision | Recall | F1 | Mean IoU TP | AP50 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in classes:
        scores = [_number(row[key]) for key in ("precision", "recall", "f1", "mean_tp_iou", "ap50")]
        lines.append(f"| {row['class_name']} | {row['ground_truth_boxes']} | {row['predicted_boxes']} | "
                     f"{row['tp']} | {row['fp']} | {row['fn']} | " + " | ".join(scores) + " |")

    supported = [row for row in classes if row["ground_truth_boxes"]]
    if supported:
        top = max(supported, key=lambda row: (row["f1"], row["ground_truth_boxes"]))
        low = sorted(supported, key=lambda row: (row["f1"], -row["ground_truth_boxes"]))[:2]
        lowest = ", ".join(f"**{row['class_name']}** (F1 {_number(row['f1'])}, {row['ground_truth_boxes']} GT)"
                           for row in low)
        lines += ["", f"**{top['class_name']}** có F1 cao nhất ({_number(top['f1'])}, "
                  f"{top['ground_truth_boxes']} GT). Các lớp có F1 thấp nhất gồm {lowest}."]
    absent = [row["class_name"] for row in classes if not row["ground_truth_boxes"]]
    if absent:
        lines += ["", f"Mẫu đánh giá thiếu GT cho {', '.join(absent)}. "
                  "Prediction ở các lớp này vẫn được tính vào FP và micro-average."]

    lines += [
        "", "## Phân tích lỗi và hàng đợi review", "",
        "Sau matching chính, mỗi prediction dư nhận tối đa một nhãn lỗi, theo thứ tự sau. "
        "Mỗi lỗi classification hoặc localization ghép một FP với một FN chưa dùng. "
        "Cặp này đóng góp một mục review, còn TP/FP/FN vẫn theo matching chính.", "",
        f"1. **Duplicate detection** — FP cùng lớp và IoU ≥ {threshold:g} với GT đã có TP.",
        f"2. **Classification error** — FP sai lớp và IoU ≥ {threshold:g} với GT còn lại.",
        f"3. **Localization error** — FP cùng lớp và {LOCALIZATION_MIN_IOU:g} ≤ IoU < {threshold:g} với GT còn lại.",
        "4. **False detection** — FP còn lại.",
        "5. **Missing object** — FN còn lại.",
        "", "| Loại lỗi | Số mục |", "| --- | ---: |",
    ]
    for kind, count in sorted(diagnostics["counts"].items(), key=lambda pair: (-pair[1], pair[0])):
        lines.append(f"| {ERROR_LABELS[kind]} | {count} |")
    if diagnostics["images"]:
        lines += ["", "Ảnh có nhiều lỗi nhất trong hàng đợi review", "",
                  "| Ảnh | Mục review | FP | FN |", "| --- | ---: | ---: | ---: |"]
        for row in diagnostics["images"][:10]:
            lines.append(f"| `{row['image']}` | {row['error_count']} | {row['fp']} | {row['fn']} |")
    lines += [
        "", "Danh sách đầy đủ và liên kết bbox theo thứ tự nhãn có trong `error_analysis.json`. "
        "Hàng đợi sắp xếp theo số lỗi, rồi theo số FN giảm dần.",
        "", "## Hạn chế và chuẩn bị cho Confidence Calibration", "",
        f"- Tập gồm {metrics['total_images']} ảnh của lượt inference đã lưu. Mức độ đại diện cho toàn bộ BDD100K "
        "và cho các lớp hiếm còn hạn chế. Một vài bbox có thể làm chỉ số thay đổi đáng kể ở lớp ít GT.",
        f"- Prediction đã được lọc ở `conf={confidence_floor}` khi inference. AP50 chỉ mô tả các detection "
        "đã lưu, nên có thể bỏ lỡ những mức recall đạt được ở confidence thấp hơn.",
        "- Các prediction `person` trên đối tượng `rider` có thể tạo FP vì benchmark này bỏ qua nhãn `rider` "
        "và chưa áp dụng vùng ignore cho `person`.",
        "- Ở bước tiếp theo, giữ liên kết confidence với từng bbox. Chuẩn bị prediction có ngưỡng xuất thấp hơn "
        "trên tập calibration có nhãn để khảo sát đường precision–recall và chọn ngưỡng. "
        "Dùng tập giữ lại độc lập để kiểm tra ngưỡng. Với lớp ít GT, tích lũy thêm mẫu trước khi chọn ngưỡng riêng.",
        "- Với lượt chạy bị thiếu confidence, khôi phục `predictions.csv` gốc hoặc dùng output đầy đủ của "
        "`scripts.inference`. File này ghi confidence theo tên ảnh và vị trí bbox trong file nhãn.",
    ]
    return "\n".join(lines) + "\n"


def write_reports(directory: Path, metrics: dict, per_class: list[dict], per_image: list[dict],
                  diagnostics: dict) -> None:
    write_json(directory / "baseline_metrics.json", metrics)
    _write_csv(directory / "per_class_metrics.csv", per_class)
    _write_csv(directory / "per_image_metrics.csv", per_image)
    write_json(directory / "error_analysis.json", diagnostics)
    (directory / "evaluation_report.md").write_text(render_report(metrics, per_class, diagnostics), encoding="utf-8")
