"""Write calibration tables, policies, plots and Vietnamese reports."""

import csv
from pathlib import Path

import yaml

from src.evaluation_io import write_json


LABELS = {"baseline": "Baseline", "global": "Global tối ưu", "per_class": "Per-class tối ưu"}


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_policy(path: Path, config: dict) -> None:
    path.write_text(yaml.safe_dump({"confidence": config}, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _number(value: float | None) -> str:
    return "—" if value is None else f"{value:.4f}"


def _comparison_table(rows: list[dict]) -> list[str]:
    lines = ["| Cấu hình | TP | FP | FN | Precision | Recall | F1 | Mean IoU TP | Cost | Giảm cost (%) |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        lines.append(f"| {LABELS[row['configuration']]} | {row['tp']} | {row['fp']} | {row['fn']} | "
                     f"{_number(row['precision'])} | {_number(row['recall'])} | {_number(row['f1'])} | "
                     f"{_number(row['mean_tp_iou'])} | {row['correction_cost']:.2f} | {_number(row['cost_reduction_pct'])} |")
    return lines


def _class_table(rows: list[dict]) -> list[str]:
    lines = ["| Lớp | GT | Pred baseline | F1 baseline | F1 global | F1 per-class | ΔFP per-class | ΔFN per-class |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    baseline = [row for row in rows if row["configuration"] == "baseline"]
    indexed = {(row["configuration"], row["project_id"]): row for row in rows}
    for row in baseline:
        global_row = indexed["global", row["project_id"]]
        per_class = indexed["per_class", row["project_id"]]
        lines.append(f"| {row['class_name']} | {row['ground_truth_boxes']} | {row['predicted_boxes']} | "
                     f"{row['f1']:.4f} | {global_row['f1']:.4f} | {per_class['f1']:.4f} | "
                     f"{per_class['fp'] - row['fp']:+d} | {per_class['fn'] - row['fn']:+d} |")
    return lines


def _plots(directory: Path, sweep: list[dict], class_sweep: list[dict], choices: list[dict],
           comparison: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    directory.mkdir()
    baseline, global_row, _ = comparison
    ticks = [row["threshold"] for row in sweep]
    for filename, ylabel, fields in (
        ("precision_recall_f1_vs_conf.png", "Tỷ lệ", {"precision": "Precision", "recall": "Recall", "f1": "F1"}),
        ("fp_fn_vs_conf.png", "Số bbox", {"fp": "FP", "fn": "FN"}),
        ("correction_cost_vs_conf.png", "Chi phí ước lượng", {"correction_cost": "Correction Cost"}),
    ):
        fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
        for key, label in fields.items():
            ax.plot(ticks, [row[key] for row in sweep], marker="o", label=label)
        ax.axvline(baseline["global_threshold"], color="0.45", linestyle="--", label="Baseline")
        ax.axvline(global_row["global_threshold"], color="#ac3b1f", linestyle=":", label="Global theo cost")
        ax.set(xlabel="Ngưỡng confidence", ylabel=ylabel, xticks=ticks)
        ax.grid(axis="y", alpha=0.2)
        ax.legend()
        fig.savefig(directory / filename, dpi=155)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
    for choice in choices:
        rows = [row for row in class_sweep if row["project_id"] == choice["project_id"]]
        line, = ax.plot(ticks, [r["f1"] for r in rows],
                        label=f"{choice['class_name']} ({choice['ground_truth_boxes']} GT)")
        selected = next(row for row in rows if row["threshold"] == choice["selected_threshold"])
        ax.scatter([selected["threshold"]], [selected["f1"]], color=line.get_color(), edgecolor="white", zorder=3)
    ax.axvline(baseline["global_threshold"], color="0.45", linestyle="--", label="Baseline")
    ax.set(xlabel="Ngưỡng confidence", ylabel="F1 (chấm tại ngưỡng đã chọn)", xticks=ticks)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    fig.savefig(directory / "per_class_f1_vs_conf.png", dpi=155)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), layout="constrained")
    groups = ([("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")],
              [("fp", "FP"), ("fn", "FN")], [("correction_cost", "Correction Cost")])
    for ax, fields in zip(axes, groups, strict=True):
        for index, row in enumerate(comparison):
            bars = ax.bar([i + (index - 1) * 0.25 for i in range(len(fields))],
                          [row[key] for key, _ in fields], width=0.24, label=LABELS[row["configuration"]])
            if len(fields) == 1:
                ax.bar_label(bars, fmt="%.1f", padding=3)
        ax.set_xticks(range(len(fields)), [label for _, label in fields])
        ax.grid(axis="y", alpha=0.2)
        ax.margins(y=0.14)
    axes[0].legend(loc="upper right", fontsize=8)
    fig.savefig(directory / "baseline_vs_calibrated.png", dpi=155)
    plt.close(fig)


def write_calibration_report(directory: Path, metadata: dict, winners: dict, detail: list[dict], sweep: list[dict],
                             class_sweep: list[dict], comparison: list[dict], classes: list[dict],
                             global_config: dict, per_class_config: dict) -> None:
    _write_csv(directory / "sweep_results.csv", sweep)
    _write_csv(directory / "per_class_sweep.csv", class_sweep)
    _write_csv(directory / "baseline_vs_calibrated.csv", comparison)
    _write_csv(directory / "baseline_vs_calibrated_per_class.csv", classes)
    write_json(directory / "best_global_config.json", {"confidence": global_config, "selection": winners,
                                                        "baseline": comparison[0]})
    write_json(directory / "best_per_class_config.json", {"confidence": per_class_config, "selection": detail,
                                                           "combined_metrics": comparison[2]})
    _write_policy(directory / "global_inference.yaml", global_config)
    _write_policy(directory / "calibrated_inference.yaml", per_class_config)
    _plots(directory / "plots", sweep, class_sweep, detail, comparison)

    baseline, global_row, class_row = comparison
    original, low = metadata["baseline_inference"], metadata["inference"]
    parity, check = metadata["offline_parity_at_baseline"], metadata["offline_settings_check"]
    cost = metadata["cost_weights"]
    mode = ("NMS-free" if low["postprocess"]["end2end"] else "Greedy NMS theo lớp")
    lines = ["# Bước 4 – Confidence Threshold Optimization", "",
             "## Baseline và phương pháp", "",
             f"Baseline dùng `{original['weights']}`, `conf={baseline['global_threshold']:g}`, `imgsz={original['imgsz']}`, "
             f"`batch={original['batch']}`, thiết bị `{original['device']}` và IoU đánh giá `{metadata['iou_threshold']:g}`. "
             f"Có {baseline['ground_truth_boxes']} GT và {baseline['predicted_boxes']} prediction trên {baseline['total_images']} ảnh. "
             "Baseline gốc ghi các tham số trên. Các trường hậu xử lý chi tiết được thu từ lượt đối chứng mới.", "",
             f"Phiên bản thực thi là Ultralytics `{low['ultralytics_version']}` và PyTorch `{low['torch_version']}`. "
             f"Hậu xử lý thực tế dùng {mode}, `iou={low['postprocess']['iou']:g}`, `max_det={low['postprocess']['max_det']}`, "
             f"`augment={low['postprocess']['augment']}` và `rect={low['postprocess']['rect']}`. "
             f"Lượt `conf={low['confidence_threshold']:g}` giữ {low['total_predictions']} bbox. "
             "Thông tin checkpoint SHA-256 và danh sách ảnh có trong `run_config.json`.", ""]
    if check:
        lines += [f"Lọc lại tại baseline khớp {parity['offline_boxes']} bbox trên {parity['images_compared']} ảnh với output trực tiếp "
                  "theo lớp, thứ tự, tọa độ và confidence trong dung sai lưu file. "
                  f"Ở ngưỡng thấp, ảnh nhiều bbox nhất có {check['largest_low_conf_export']} bbox, dưới giới hạn {check['max_det']}. "
                  "Với thứ tự confidence giảm dần, loại bbox điểm thấp trước hay sau greedy NMS cùng lớp giữ nguyên các bbox điểm cao. "
                  "Bộ lọc dùng điều kiện `confidence > threshold` theo FP32 của Ultralytics. "
                  "Khi đổi backend, NMS hoặc giới hạn detection, cần kiểm tra lại tính tương đương.", ""]
    else:
        lines += ["Sweep dùng output inference riêng cho từng ngưỡng. Điểm per-class ghép các bbox theo class ID.", ""]
    error_counts = ", ".join(f"`{name}` {count}" for name, count in metadata["baseline_error_counts"].items())
    lines += [f"Phân tích lỗi baseline ghi {error_counts}.", "",
              f"Correction Cost = FN × {cost['add']:g} + FP × {cost['delete']:g}. Mỗi bbox dư hoặc thiếu được tính một lần. "
              "Chỉ số này ước lượng khối lượng thao tác và chưa được đo bằng thời gian trong CVAT.", "",
              "## Global Threshold Sweep", "",
              "| Tiêu chí | Ngưỡng | Precision | Recall | F1 | Cost |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    selected_rows = [("Baseline", {"threshold": baseline["global_threshold"], **baseline})]
    selected_rows += [(label, winners[key]) for key, label in (("best_cost", "Cost thấp nhất, được chọn"),
                      ("best_f1", "F1 cao nhất"), ("best_recall", "Recall cao nhất"), ("best_precision", "Precision cao nhất"))]
    for label, row in selected_rows:
        if row is not None:
            lines.append(f"| {label} | {row['threshold']:g} | {row['precision']:.4f} | {row['recall']:.4f} | "
                         f"{row['f1']:.4f} | {row['correction_cost']:.2f} |")
    lines += ["", "Ưu tiên Correction Cost thấp nhất vì với trọng số hiện tại việc bổ sung bbox thiếu tốn hơn xóa bbox dư. "
              "Nếu bằng cost, ưu tiên recall, rồi precision, rồi ngưỡng thấp hơn. "
              "Precision cao nhất xét những ngưỡng có ít nhất một prediction. Sweep chọn ngưỡng bằng các chỉ số tại từng điểm vận hành.", "",
              "## Ngưỡng theo lớp", "",
              "| Lớp | GT | Ngưỡng F1 cao nhất | Ngưỡng cost thấp nhất | Ngưỡng dùng | Cơ sở |",
              "| --- | ---: | ---: | ---: | ---: | --- |"]
    for row in detail:
        f1 = f"{row['best_f1']['threshold']:g}" if row["best_f1"] is not None else "—"
        best = f"{row['best_cost']['threshold']:g}" if row["best_cost"] is not None else "—"
        basis = f"Fallback global, dưới {metadata['minimum_class_ground_truth']} GT" if row["uses_global_fallback"] else "Cost thấp nhất"
        lines.append(f"| {row['class_name']} | {row['ground_truth_boxes']} | {f1} | {best} | {row['selected_threshold']:g} | {basis} |")
    lines += ["", "## So sánh trên tập calibration", "", *_comparison_table(comparison), "", *_class_table(classes), "",
              f"Global thay đổi FP {global_row['fp'] - baseline['fp']:+d} và FN {global_row['fn'] - baseline['fn']:+d} so với baseline. "
              f"Per-class thay đổi FP {class_row['fp'] - baseline['fp']:+d} và FN {class_row['fn'] - baseline['fn']:+d}. "
              f"Chênh lệch cost per-class trừ global là {class_row['correction_cost'] - global_row['correction_cost']:+.2f}.", "",
              "## Phạm vi kết quả", "",
              "Các ngưỡng được chọn trên 100 ảnh đã dùng ở Bước 3. Đánh giá ảnh độc lập chạy riêng với YAML đã chốt. "
              "Những lớp ít hoặc thiếu GT dùng ngưỡng global. `rider` và `traffic sign` vẫn ở ngoài taxonomy V1. "
              "Trước khi áp dụng rộng, cần theo dõi workload thật của annotator để kiểm tra các trọng số chi phí."]
    (directory / "calibration_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_validation_report(directory: Path, comparison: list[dict], classes: list[dict]) -> None:
    _write_csv(directory / "baseline_vs_calibrated.csv", comparison)
    _write_csv(directory / "baseline_vs_calibrated_per_class.csv", classes)
    write_json(directory / "validation_metrics.json", {"overall": comparison, "per_class": classes})
    lines = ["# Đánh giá độc lập với ngưỡng đã chốt", "",
             f"Đánh giá **{comparison[0]['total_images']} ảnh** có Ground Truth, đã đối chiếu ID ảnh và SHA-256 với tập calibration. "
             "Cả ba cấu hình dùng chung prediction thấp và Ground Truth của nhóm này. "
             "Các ngưỡng được nạp từ cấu hình đã chốt sau sweep. Mẫu này thuộc cùng split BDD100K val và đo khả năng chuyển ngưỡng sang ảnh khác trong split.", "",
             *_comparison_table(comparison), "", *_class_table(classes), "",
             "Các kết quả ở đây dùng để kiểm chứng chính sách đã chọn. Giữ nguyên ngưỡng khi đọc kết quả này."]
    (directory / "validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
