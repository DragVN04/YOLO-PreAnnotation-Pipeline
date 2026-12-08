"""Produce the benchmark tables, Vietnamese report and plots from verified pilot data."""

from pathlib import Path

from scripts.prepare_pilot import write_csv
from scripts.summarize_pilot import ARMS
from src.correction_analysis import EDIT_TYPES
from src.evaluation_io import ROOT


RATE_KEYS = ("correction_rate_pct", "acceptance_rate_pct", "addition_rate_pct")
TIME_KEYS = ("annotation_seconds", "review_seconds", "total_seconds", "seconds_per_image", "avg_annotation_seconds",
             "avg_review_seconds", "median_seconds", "seconds_per_gt")


def value(number: float | None, percent: bool = False) -> str:
    if number is None:
        return "N/A"
    return f"{number:.2f}%" if percent else f"{number:.2f}"


def write_report(stage: Path, summary: dict, audit: dict, diagnostics: dict, correction: dict) -> None:
    timing, quality = summary["time"], summary["quality"]
    comparison = []
    for source in quality:
        arm = source["arm"]
        comparison.append({**source, **{key: (timing["by_arm"] or {}).get(arm, {}).get(key) for key in TIME_KEYS},
                           "time_saved_pct": timing["time_saved_pct"] if arm == "ai_assisted" else None,
                           "speed_up": timing["speed_up"] if arm == "ai_assisted" else None,
                           **{key: correction.get(key) if arm == "ai_assisted" else None for key in RATE_KEYS}})
    write_csv(stage / "benchmark_comparison.csv", tuple(comparison[0]), comparison)
    fields = ("pair_id", "manual", "ai_assisted")
    write_csv(stage / "time_by_pair.csv", fields, timing["by_pair"])

    lines = ["# Benchmark V1 — Kết quả pilot Manual và AI-assisted", "",
             "## Mục tiêu, dữ liệu và thiết lập", "",
             "Đánh giá khả năng giảm công gán nhãn với YOLO26 và CVAT trên ảnh BDD100K. Manual tạo nhãn từ ảnh trống. "
             "AI-assisted bắt đầu từ gói pre-label đã calibration và kết thúc bằng bản xuất CVAT sau hiệu chỉnh.", "",
             f"Đối chiếu bbox trên taxonomy 8 lớp ở IoU ≥ {summary['evaluation_iou']:g}, cùng lớp, one-to-one. "
             "Ảnh được ghép theo tên, kiểm tra kích thước và SHA-256. Tọa độ và thứ tự GT được đối chiếu trực tiếp với JSON BDD100K gốc.", "",
             "| Luồng | Ảnh | GT | Bbox nhỏ | GT/ảnh | Diện tích bbox trung vị (px²) | Day / Night / Dawn-Dusk |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm, row in audit["arms"].items():
        light = row["timeofday"]
        counts = " / ".join(str(light.get(key, 0)) for key in ("daytime", "night", "dawn/dusk"))
        lines.append(f"| {ARMS[arm]} | {row['images']} | {row['gt_boxes']} | {row['small_gt_boxes']} | "
                     f"{row['mean_boxes_per_image']:.1f} | {value(row['median_area_px2'])} | {counts} |")
    pairs = audit["pairs"]
    lines += ["", f"Cùng ánh sáng {sum(row['same_light'] for row in pairs)}/{len(pairs)} cặp, cùng loại cảnh "
              f"{sum(row['same_scene'] for row in pairs)}/{len(pairs)}, cùng thời tiết {sum(row['same_weather'] for row in pairs)}/{len(pairs)}. "
              f"Chênh số GT trong một cặp lớn nhất là {max(row['gt_box_gap'] for row in pairs)}. "
              f"Có {len(audit['calibration_overlap'])} ảnh trùng calibration theo ID hoặc SHA-256. "
              f"Có {audit['image_digest_collision_count']} ảnh trùng nội dung trong lô pilot.", "",
              "## Chất lượng annotation", "",
              "| Luồng | Ảnh | GT | Bbox cuối | TP | FP | FN | Precision | Recall | F1 | Mean IoU TP |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in quality:
        lines.append(f"| {ARMS[row['arm']]} | {row['images']} | {row['ground_truth_boxes']} | {row['predicted_boxes']} | "
                     f"{row['tp']} | {row['fp']} | {row['fn']} | {row['precision']:.2%} | {row['recall']:.2%} | "
                     f"{row['f1']:.2%} | {value(row['mean_tp_iou'])} |")
    lines += ["", f"Chênh F1 của AI-assisted so với Manual là {100 * summary['ai_minus_manual']['f1']:+.2f} điểm phần trăm. "
              "Hai luồng dùng ảnh khác nhau và cỡ mẫu nhỏ, nên chênh lệch này chỉ mô tả pilot.", "", "## Time Saved", ""]
    if timing["by_arm"] is None:
        lines += [f"**N/A.** CSV có {timing['synthetic_rows']} dòng ước lượng, {timing['malformed_rows']} dòng sai định dạng số, "
                  f"{timing['incomplete_rows']} dòng thiếu thời gian và {len(timing['missing_images'])} ảnh thiếu bản ghi. "
                  "Số liệu mô phỏng hoặc sai cột được loại khỏi phép so sánh thời gian."]
    else:
        lines += ["| Luồng | Gán nhãn (s) | Review (s) | Tổng (s) | Trung bình/ảnh (s) | Trung vị/ảnh (s) | Giây/GT |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for arm, row in timing["by_arm"].items():
            lines.append("| " + " | ".join([ARMS[arm], *[value(row[key]) for key in (
                "annotation_seconds", "review_seconds", "total_seconds", "seconds_per_image", "median_seconds", "seconds_per_gt")]]) + " |")
        lines += ["", f"Time Saved {value(timing['time_saved_pct'], True)}. Speed-up {value(timing['speed_up'])}×."]
    ref = summary["inference_reference"]
    lines += ["", f"Inference tham chiếu {value(ref['seconds'])} giây cho batch chạy đã lưu ({ref['images'] or 'N/A'} ảnh). "
              "Đây là thời gian của lượt inference nguồn, được ghi riêng khỏi thời gian thao tác của người gán nhãn.",
              "", "## Correction Rate", ""]
    if correction["available"]:
        edits = correction["totals"]
        lines.append(f"AI-assisted có {edits['initial_boxes']} pre-label ban đầu và {edits['final_boxes']} bbox cuối. "
                     f"Đối chiếu được {edits['unchanged']} giữ nguyên, {edits['adjusted']} chỉnh vị trí, "
                     f"{edits['relabelled']} đổi lớp, {edits['adjusted_and_relabelled']} vừa chỉnh vừa đổi lớp, "
                     f"{edits['deleted']} bị xóa và {edits['added']} được thêm.")
        lines += ["", f"Correction Rate **{value(correction['correction_rate_pct'], True)}**, Acceptance Rate "
                  f"**{value(correction['acceptance_rate_pct'], True)}**, Addition Rate **{value(correction['addition_rate_pct'], True)}**.", "",
                  f"Match one-to-one ưu tiên bbox cùng lớp và mỗi cạnh lệch tối đa 1 pixel. Các cặp còn lại được nối theo vị trí "
                  f"hoặc IoU ≥ {correction['match_iou']:g}. Mỗi bbox vừa chỉnh vừa đổi lớp chỉ được tính một lần trong Correction Rate. "
                  "Các số là phép suy từ hai trạng thái đã lưu. Thay đổi lớn có thể xuất hiện dưới dạng một box xóa và một box thêm."]
        before, after = summary["before_after"].values()
        lines += ["", f"Trên cùng ảnh AI-assisted, F1 trước và sau hiệu chỉnh lần lượt là {before['f1']:.2%} và {after['f1']:.2%}. "
                  f"FP thay đổi từ {before['fp']} thành {after['fp']}, FN từ {before['fn']} thành {after['fn']}."]
    else:
        lines.append("**N/A.** Thiếu gói pre-label ban đầu.")
    lines += ["", "## Nguyên nhân Recall thấp", "",
              "| Luồng | GT chưa khớp không có cặp chẩn đoán | Sai lớp | Lệch vị trí | FP còn lại | Duplicate |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for arm, diagnostic in diagnostics.items():
        counts = diagnostic["error_types"]
        lines.append(f"| {ARMS[arm]} | {counts['missing_object']} | {counts['classification_error']} | "
                     f"{counts['localization_error']} | {counts['false_detection']} | {counts['duplicate_detection']} |")
    lines += ["", "GT chưa khớp là khác biệt so với tham chiếu BDD100K. Cần xem ảnh và quy tắc phạm vi gán nhãn trước khi quy mọi khác biệt cho annotator. "
              "Tên ảnh, kích thước, taxonomy và tọa độ GT đã qua kiểm tra. Sai lớp và lệch vị trí được phân loại bằng độ chồng lấn.", "",
              "| Luồng | Nhóm GT | Tổng GT | FN | Recall |", "| --- | --- | ---: | ---: | ---: |"]
    for arm, diagnostic in diagnostics.items():
        for key, row in diagnostic["attributes"].items():
            lines.append(f"| {ARMS[arm]} | {key} | {row['gt']} | {row['fn']} | "
                         f"{value(row['recall'] * 100 if row['recall'] is not None else None, True)} |")
    lines += ["", "Một bbox có thể vừa nhỏ, vừa bị che hoặc cắt. Xem từng ảnh có FN cao trong `recall_error_analysis.json` và thư mục `visualizations/`.",
              "", "## Hạn chế và kết luận", "",
              "Đây là kết quả pilot trên 10 cặp ảnh của BDD100K val. Hai luồng có quy mô GT và ánh sáng gần nhau, còn khác về phân bố lớp, "
              "cảnh và thời tiết. Cần chốt quy tắc gán nhãn và tiêu chí chất lượng với mentor, ghi thời gian thật và đánh giá trên tập riêng "
              "trước khi kết luận lợi ích về thời gian ở cùng mức chất lượng.", "", "## Checklist bàn giao V1", "",
              "| Mục | Trạng thái | Bằng chứng |", "| --- | --- | --- |"]
    for label, evidence, partial in (
        ("Dataset BDD100K", summary["ground_truth"], False),
        ("Thống kê taxonomy và phân bố", "reports/taxonomy/mapping_report.json", False),
        ("Taxonomy 8 lớp", summary["taxonomy"], False),
        ("Data Quality Audit", "dataset_comparability.json", False),
        ("Ground Truth Visualization", "visualizations/", False),
        ("Lựa chọn tập thực nghiệm", "dataset_comparability.json", True),
        ("YOLO26 pretrained inference", ref["file"], False),
        ("Chuyển định dạng annotation", summary["ground_truth"], False),
        ("Import annotation lên CVAT", summary["exports"]["ai_assisted"], False),
        ("Manual Annotation", summary["exports"]["manual"], False),
        ("AI-assisted Annotation", summary["exports"]["ai_assisted"], False),
        ("Precision, Recall, F1", "benchmark_comparison.csv", False),
        ("Correction Rate", "correction_summary.json", not correction["available"]),
        ("Benchmark Report", "benchmark_report.md", True),
    ):
        exists = (stage / evidence).exists() or (ROOT / evidence).exists() or evidence == "benchmark_report.md"
        state = ("PARTIAL" if partial else "COMPLETED") if exists else "NOT COMPLETED"
        lines.append(f"| {label} | {state} | `{evidence}` |")
    time_status = "COMPLETED" if timing["by_arm"] is not None else "NOT COMPLETED"
    lines.append(f"| Time Saved | {time_status} | `time_analysis.csv`, `benchmark_summary.json` |")
    (stage / "benchmark_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_plots(directory: Path, summary: dict, classes: list[dict], correction: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    directory.mkdir()

    def bars(filename, categories, series, ylabel, fraction=False):
        fig, ax = plt.subplots(figsize=(max(6.5, 0.92 * len(categories)), 4), layout="constrained")
        width = 0.72 / len(series)
        for index, (label, values) in enumerate(series.items()):
            bars = ax.bar([i + (index - (len(series) - 1) / 2) * width for i in range(len(categories))],
                          values, width=width, label=label)
            if len(categories) <= 6:
                ax.bar_label(bars, fmt="%.2f" if fraction else "%.0f", padding=3, fontsize=8)
        ax.set_xticks(range(len(categories)), categories, rotation=18 if len(categories) > 5 else 0)
        ax.set_ylabel(ylabel)
        if fraction:
            ax.set_ylim(0, 1.10)
        else:
            ax.margins(y=0.20)
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
        if len(series) > 1:
            ax.legend(loc="best")
        fig.savefig(directory / filename, dpi=150)
        plt.close(fig)

    quality = summary["quality"]
    metrics = ("precision", "recall", "f1")
    bars("quality.png", ["Precision", "Recall", "F1"], {ARMS[row["arm"]]: [row[key] for key in metrics]
                                                           for row in quality}, "Tỷ lệ", True)
    bars("tp_fp_fn.png", ["TP", "FP", "FN"], {ARMS[row["arm"]]: [row[key] for key in ("tp", "fp", "fn")]
                                               for row in quality}, "Số bbox")
    names = [row["class_name"] for row in classes if row["arm"] == "manual"]
    for key, file, label in (("f1", "per_class_f1.png", "F1"), ("fn", "per_class_fn.png", "FN (bbox)"),
                             ("fp", "per_class_fp.png", "FP (bbox)")):
        bars(file, names, {title: [row[key] for row in classes if row["arm"] == arm]
                           for arm, title in ARMS.items()}, label, key == "f1")
    if correction["available"]:
        bars("correction_breakdown.png", ["Giữ", "Chỉnh", "Đổi lớp", "Chỉnh + đổi", "Xóa", "Thêm"],
             {"BBox": [correction["totals"][key] for key in EDIT_TYPES]}, "Số bbox")
        bars("before_after.png", ["Precision", "Recall", "F1"], {title: [summary["before_after"][key][metric] for metric in metrics]
             for key, title in (("initial", "Pre-label"), ("final", "Nhãn cuối"))}, "Tỷ lệ", True)
    if summary["time"]["by_arm"] is not None:
        for key in ("annotation_seconds", "review_seconds", "total_seconds"):
            bars(f"{key}.png", ["Manual", "AI-assisted"], {"Giây": [summary["time"]["by_arm"][arm][key]
                                                                  for arm in ARMS]}, key.replace("_seconds", ""))
