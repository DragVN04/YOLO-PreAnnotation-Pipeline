import {
   $,
   api,
   cards,
   download,
   escapeHtml as esc,
   hasNumber,
   notice,
   number,
   panel,
   percent,
   points,
   table,
} from "./dashboard-ui.js";
import {
   leaveEvaluation,
   showEvaluation,
} from "./dashboard-evaluation.js?v=run-ground-truth-chart";

const titles = {
   evaluation: "Baseline đã lưu",
   qa: "Đối chiếu trực quan GT và pre-label",
   validation: "Validation độc lập",
   calibration: "Tập chọn ngưỡng confidence",
   benchmark: "Báo cáo pilot",
};
const reportNames = {
   evaluation: "Baseline",
   qa: "Đối chiếu trực quan",
   validation: "Validation độc lập",
   calibration: "Chọn ngưỡng confidence",
   benchmark: "Pilot Manual / AI-assisted",
};
const reportDate = new Intl.DateTimeFormat("vi-VN", {
   day: "2-digit",
   month: "2-digit",
   year: "numeric",
   hour: "2-digit",
   minute: "2-digit",
   hourCycle: "h23",
   timeZone: "Asia/Ho_Chi_Minh",
});
const profiles = {
   baseline: "Baseline",
   global: "Global",
   per_class: "Per-class",
};
const arms = { manual: "Manual", ai_assisted: "AI-assisted" };
const artifactNames = {
   report: "Tải báo cáo Markdown",
   comparison: "Tải bảng CSV",
   classes: "CSV theo lớp",
   images: "CSV theo ảnh",
   sweep: "CSV sweep",
   profile: "YAML Per-class",
   "global-profile": "YAML Global",
   correction: "CSV hiệu chỉnh",
   "cvat-working-time": "Tải CSV log thời gian CVAT",
   index: "CSV đối chiếu",
   "plot-quality": "Biểu đồ chất lượng",
   "plot-cost": "Biểu đồ Correction Cost",
   "plot-error": "Biểu đồ FP và FN",
   "plot-class": "Biểu đồ F1 theo lớp",
   "plot-correction": "Biểu đồ phân loại hiệu chỉnh",
   "plot-before-after": "Biểu đồ trước và sau hiệu chỉnh",
   "plot-timing": "Biểu đồ thời gian thao tác",
};
const fields = {
   ground_truth_boxes: ["GT"],
   predicted_boxes: ["BBox"],
   tp: ["TP"],
   fp: ["FP"],
   fn: ["FN"],
   precision: ["Precision", percent],
   recall: ["Recall", percent],
   f1: ["F1", percent],
   mean_tp_iou: ["Mean IoU TP", percent],
   ap50: ["AP50", percent],
   total_images: ["Ảnh"],
   global_threshold: ["Ngưỡng global"],
   threshold: ["Ngưỡng"],
   correction_cost: ["Correction Cost"],
   cost_reduction_pct: ["Giảm cost", points],
};
const qualityFields = [
   "ground_truth_boxes",
   "predicted_boxes",
   "tp",
   "fp",
   "fn",
   "precision",
   "recall",
   "f1",
   "mean_tp_iou",
];
const costFields = [
   "tp",
   "fp",
   "fn",
   "precision",
   "recall",
   "f1",
   "correction_cost",
];
let catalog;

const field = (key) => [
   fields[key][0],
   (row) => (fields[key][1] || number)(row[key]),
];
const classColumn = ["Lớp", (row) => row.class_name];

function reportUrl(kind, id) {
   return (
      "/api/reports/" + encodeURIComponent(kind) + "/" + encodeURIComponent(id)
   );
}

function dateText(timestamp) {
   const date = new Date(timestamp);
   return timestamp && Number.isFinite(date.valueOf())
      ? reportDate.format(date)
      : "Chưa có ngày";
}

function reportOption(kind, report) {
   const images = report.metadata.image_count;
   return new Option(
      reportNames[kind] +
         " · " +
         number(images) +
         " ảnh · " +
         dateText(report.reported_at),
      report.id,
   );
}

function reportGroup(label, kind, choices) {
   const group = document.createElement("optgroup");
   group.label = label;
   group.append(...choices.map((report) => reportOption(kind, report)));
   return group;
}

function confidenceText(metadata) {
   const thresholds = Object.entries(metadata.thresholds).filter(([, value]) =>
      hasNumber(value),
   );
   if (thresholds.length) {
      return thresholds
         .map(
            ([name, value]) =>
               profiles[name] +
               " " +
               number(value) +
               (name === "per_class" ? " (fallback)" : ""),
         )
         .join(" · ");
   }
   const profile = metadata.confidence_profile;
   if (profile?.mode === "per_class")
      return "Theo lớp · fallback " + number(profile.global_threshold);
   return number(profile?.global_threshold ?? metadata.confidence);
}

function renderReportSource(picker, report) {
   $(".provenance", picker).textContent =
      (report.date_source === "file"
         ? "Ngày cập nhật tệp · "
         : "Ngày thực hiện · ") + dateText(report.reported_at);
   const metadata = report.metadata;
   $(".report-metadata", picker).innerHTML = [
      ["Model", metadata.model ?? "N/A"],
      ["Số ảnh trong báo cáo", number(metadata.image_count)],
      ["Confidence", confidenceText(metadata)],
      ["IoU threshold", number(metadata.iou)],
   ]
      .map(
         ([label, value]) =>
            "<div><dt>" + esc(label) + "</dt><dd>" + esc(value) + "</dd></div>",
      )
      .join("");
   $(".report-source code", picker).textContent = report.source;
}

function context(...parts) {
   return (
      '<p class="report-context">' +
      parts.filter(Boolean).map(esc).join(" · ") +
      "</p>"
   );
}

function links(kind, report, keys) {
   const available = keys.filter((key) => report.artifacts.includes(key));
   if (!available.length)
      return notice("Chưa có file tải xuống cho báo cáo này.");
   return (
      '<div class="actions">' +
      available
         .map((key) =>
            download(
               reportUrl(kind, report.id) +
                  "/artifacts/" +
                  key +
                  "?download=true",
               artifactNames[key],
            ),
         )
         .join("") +
      "</div>"
   );
}

function plots(kind, report, keys) {
   const available = keys.filter((key) => report.artifacts.includes(key));
   if (!available.length) return notice("Chưa có biểu đồ đã lưu.");
   return (
      '<details><summary>Xem biểu đồ đã lưu</summary><div class="plot-items">' +
      available
         .map((key) => {
            const url = reportUrl(kind, report.id) + "/artifacts/" + key;
            return (
               '<figure><img loading="lazy" src="' +
               esc(url) +
               '" alt="' +
               esc(artifactNames[key]) +
               '"><figcaption>' +
               download(
                  url + "?download=true",
                  "Tải " + artifactNames[key].toLowerCase(),
               ) +
               "</figcaption></figure>"
            );
         })
         .join("") +
      "</div></details>"
   );
}

function compareChart(rows, keys, names = arms, nameField = "arm") {
   const classes = ["series-manual", "series-assisted"];
   return (
      '<div class="legend">' +
      rows
         .map(
            (row, i) =>
               '<span class="' +
               classes[i] +
               '"><i aria-hidden="true"></i>' +
               esc(names[row[nameField]]) +
               "</span>",
         )
         .join("") +
      '</div><div class="comparison-chart">' +
      keys
         .map(
            (key) =>
               '<div class="chart-group"><h3>' +
               esc(fields[key][0]) +
               "</h3>" +
               rows
                  .map((row, i) => {
                     const width = hasNumber(row[key])
                        ? Math.min(100, Math.max(0, row[key] * 100))
                        : 0;
                     return (
                        '<div class="bar-row ' +
                        classes[i] +
                        '"><div class="track" aria-hidden="true"><span class="fill" style="width:' +
                        width +
                        '%"></span></div><span><span class="sr-only">' +
                        esc(names[row[nameField]]) +
                        " </span>" +
                        percent(row[key]) +
                        "</span></div>"
                     );
                  })
                  .join("") +
               "</div>",
         )
         .join("") +
      "</div>"
   );
}

function renderEvaluation(report, target) {
   const micro = report.micro;
   const columns = [
      ["Phạm vi", (row) => row.scope],
      ...qualityFields.map(field),
      ["mAP50", (row) => percent(row.map50)],
   ];
   const sorted = report.images || [];
   const subset = report.total_images < report.cohort_size;
   target.innerHTML =
      cards([
         [
            "Precision micro",
            percent(micro.precision),
            number(micro.tp) + " TP",
         ],
         ["Recall micro", percent(micro.recall), number(micro.fn) + " FN"],
         ["F1 micro", percent(micro.f1), number(report.total_images) + " ảnh"],
         ["mAP50", percent(report.map50), "Ngưỡng IoU AP = 0,5"],
         [
            "Mean IoU micro",
            percent(micro.mean_tp_iou),
            number(micro.fp) + " FP",
         ],
      ]) +
      panel(
         subset ? "Kết quả tập ảnh đã chọn" : "Kết quả tổng thể",
         context(
            subset &&
               number(report.total_images) +
                  " / " +
                  number(report.cohort_size) +
                  " ảnh đầu theo tên",
            report.prediction && "Predictions " + report.prediction,
            report.ground_truth && "Nguồn ground truth " + report.ground_truth,
            "Ngưỡng confidence " +
               number(report.inference.confidence_threshold),
            "Kích thước inference " + number(report.inference.imgsz),
            "Ảnh không có prediction " +
               number(report.images_without_predictions),
         ) +
            table(columns, [
               { scope: "Micro", ...micro, map50: report.map50 },
               { scope: "Macro", ...report.macro },
            ]) +
            compareChart(
               [
                  { ...micro, scope: "micro" },
                  { ...report.macro, scope: "macro" },
               ],
               ["precision", "recall", "f1"],
               { micro: "Micro", macro: "Macro" },
               "scope",
            ) +
            '<div class="actions"><a class="button" href="#evaluation?view=visual">Xem ảnh QA tham chiếu</a></div>',
      ) +
      panel(
         "Chỉ số theo lớp",
         table(
            [classColumn, ...qualityFields.map(field), field("ap50")],
            report.classes,
         ),
      ) +
      panel(
         "Kết quả theo ảnh",
         '<details><summary>Xem kết quả theo ảnh</summary><div class="sort-controls"><label class="filter-label">Tìm tên ảnh ' +
            '<input type="search" id="evaluation-image-search"></label><span class="muted" id="evaluation-image-matches" role="status"></span>' +
            '<label class="filter-label">Sắp xếp <select id="evaluation-sort"><option value="fn">FN giảm dần</option>' +
            '<option value="fp">FP giảm dần</option><option value="image">Tên ảnh</option></select></label></div><div id="evaluation-rows"></div></details>',
      ) +
      (subset
         ? ""
         : panel(
              "Tải báo cáo và dữ liệu",
              links("evaluation", report, ["report", "classes", "images"]),
           ));
   const search = $("#evaluation-image-search", target);
   const renderRows = () => {
      const key = $("#evaluation-sort").value;
      const query = search.value.trim().toLocaleLowerCase("vi");
      const ordered = sorted
         .filter((row) => row.image.toLocaleLowerCase("vi").includes(query))
         .sort((a, b) =>
            key === "image"
               ? a.image.localeCompare(b.image)
               : (b[key] ?? -1) - (a[key] ?? -1) ||
                 a.image.localeCompare(b.image),
         );
      $("#evaluation-image-matches").textContent =
         number(ordered.length) + " / " + number(sorted.length) + " ảnh";
      $("#evaluation-rows").innerHTML =
         query && !ordered.length
            ? notice("Không có ảnh nào khớp tên đã tìm.")
            : table(
                 [["Ảnh", (row) => row.image], ...qualityFields.map(field)],
                 ordered,
                 { scrolling: true, label: "Kết quả Evaluation theo ảnh" },
              );
   };
   search.addEventListener("input", renderRows);
   $("#evaluation-sort").addEventListener("change", renderRows);
   renderRows();
}

function renderQa(report, target) {
   target.innerHTML = panel(
      "Ảnh tham chiếu · Ground truth và pre-label",
      context(
         number(report.total_images) + " ảnh",
         "IoU " + number(report.iou),
         report.ground_truth && "GT " + report.ground_truth,
         report.prediction && "Predictions " + report.prediction,
      ) +
         (report.images.length
            ? `<div class="evaluation-gallery-toolbar">
      <label class="field">Tìm tên ảnh <input id="qa-search" type="search"></label>
      <label class="field">Ảnh đối chiếu <select id="qa-availability"><option value="">Tất cả</option>
         <option value="available">Có ảnh</option><option value="missing">Thiếu ảnh</option></select></label>
      </div><div id="qa-gallery"></div><div id="qa-preview"></div>`
            : notice("Chưa có ảnh so sánh đã lưu.")) +
         '<div class="actions">' +
         links("qa", report, ["index"]) +
         "</div>",
   );
   if (!report.images.length) return;
   const search = $("#qa-search", target);
   const availability = $("#qa-availability", target);
   const gallery = $("#qa-gallery", target);
   const preview = $("#qa-preview", target);
   const url = (row) =>
      reportUrl("qa", report.id) + "/artifacts/" + row.artifact;
   const size = 8;
   let index = 0;
   let matches = report.images;
   function draw() {
      if (!matches.length) {
         gallery.innerHTML = notice("Không có ảnh nào khớp bộ lọc.");
         preview.replaceChildren();
         return;
      }
      const row = matches[index];
      const start = Math.floor(index / size) * size;
      gallery.innerHTML =
         '<div class="section-header evaluation-gallery-controls">' +
         '<label class="field">Ảnh QA <select id="qa-image" aria-label="Ảnh QA"></select></label><div class="actions">' +
         '<button class="button" type="button" data-offset="-1"' +
         (!index ? " disabled" : "") +
         ">Ảnh trước</button>" +
         '<button class="button" type="button" data-offset="1"' +
         (index + 1 === matches.length ? " disabled" : "") +
         ">Ảnh sau</button></div></div>" +
         '<div class="evaluation-thumbnails">' +
         matches
            .slice(start, start + size)
            .map(
               (item, i) =>
                  '<button type="button" data-qa-index="' +
                  (start + i) +
                  '" aria-pressed="' +
                  (start + i === index) +
                  '">' +
                  (item.artifact
                     ? '<img loading="lazy" src="' +
                       esc(url(item)) +
                       '" alt="">'
                     : '<span class="muted">Thiếu ảnh</span>') +
                  "<span>" +
                  esc(item.image) +
                  "</span></button>",
            )
            .join("") +
         "</div>";
      const select = $("#qa-image", gallery);
      select.append(
         ...matches.map(
            (item, i) =>
               new Option(
                  i + 1 + " / " + matches.length + " · " + item.image,
                  i,
               ),
         ),
      );
      select.value = index;
      select.addEventListener("change", () => {
         index = Number(select.value);
         draw();
         $("#qa-image", gallery).focus();
      });
      for (const button of gallery.querySelectorAll(
         "[data-offset], [data-qa-index]",
      )) {
         button.addEventListener("click", () => {
            index =
               button.dataset.qaIndex === undefined
                  ? index + Number(button.dataset.offset)
                  : Number(button.dataset.qaIndex);
            draw();
            const replacement = gallery.querySelector(
               button.dataset.qaIndex === undefined
                  ? '[data-offset="' +
                       button.dataset.offset +
                       '"]:not(:disabled)'
                  : '[aria-pressed="true"]',
            );
            (replacement ?? $("#qa-image", gallery)).focus({
               preventScroll: true,
            });
         });
      }
      if (!row.artifact) {
         preview.innerHTML = notice(
            "Thiếu ảnh so sánh của bản ghi này.",
            "warning",
         );
         return;
      }
      preview.innerHTML =
         '<figure class="qa-image"><img src="' +
         esc(url(row)) +
         '" alt="Đối chiếu ground truth và pre-label của ' +
         esc(row.image) +
         '"><figcaption class="section-header"><span>' +
         esc(
            "GT " +
               number(row.gt_boxes) +
               " · Pred " +
               number(row.predicted_boxes) +
               " · TP " +
               number(row.tp) +
               " · FP " +
               number(row.fp) +
               " · FN " +
               number(row.fn),
         ) +
         '</span><a class="button" target="_blank" rel="noopener" href="' +
         esc(url(row)) +
         '">Mở ảnh lớn ↗</a></figcaption></figure>';
      const image = $("img", preview);
      image.addEventListener("error", () => {
         if (image.isConnected)
            preview.innerHTML = notice("Không mở được ảnh đối chiếu.", "error");
      });
   }
   function applyFilters() {
      const query = search.value.trim().toLocaleLowerCase("vi");
      matches = report.images.filter(
         (row) =>
            row.image.toLocaleLowerCase("vi").includes(query) &&
            (!availability.value ||
               Boolean(row.artifact) === (availability.value === "available")),
      );
      index = 0;
      draw();
   }
   search.addEventListener("input", applyFilters);
   availability.addEventListener("change", applyFilters);
   draw();
}

function renderValidation(report, target) {
   target.innerHTML =
      panel(
         "Các cấu hình trên tập độc lập",
         context(
            "IoU " + number(report.iou),
            report.ground_truth && "GT " + report.ground_truth,
            report.calibration_source &&
               "Ngưỡng từ " + report.calibration_source,
         ) +
            table(
               [
                  ["Profile", (row) => profiles[row.configuration]],
                  ...[
                     "total_images",
                     "ground_truth_boxes",
                     "global_threshold",
                     ...costFields,
                     "cost_reduction_pct",
                  ].map(field),
               ],
               report.rows,
            ) +
            notice(
               "Correction Cost là ước lượng theo trọng số. FN × " +
                  number(report.cost_weights.add) +
                  " + FP × " +
                  number(report.cost_weights.delete) +
                  ". Time Saved được đọc riêng từ log gán nhãn.",
            ) +
            "<details><summary>Validation theo lớp</summary>" +
            table(
               [
                  ["Profile", (row) => profiles[row.configuration]],
                  classColumn,
                  field("threshold"),
                  ...costFields.map(field),
               ],
               report.classes,
               { scrolling: true, label: "Validation theo lớp" },
            ) +
            "</details>",
      ) +
      panel(
         "Tải artifact Validation",
         links("validation", report, ["report", "comparison", "classes"]),
      );
}

function renderCalibration(report, target) {
   target.innerHTML =
      panel(
         "Ngưỡng đã chọn",
         context(
            number(report.total_images) + " ảnh dùng chọn ngưỡng",
            "IoU " + number(report.iou),
            "Ngưỡng Global " + number(report.global?.global_threshold),
            "Fallback Per-class " + number(report.per_class?.global_threshold),
         ) +
            table(
               [
                  classColumn,
                  ["GT", (row) => number(row.ground_truth_boxes)],
                  ["Ngưỡng", (row) => number(row.selected_threshold)],
                  [
                     "Dùng fallback global",
                     (row) =>
                        row.uses_global_fallback == null
                           ? "N/A"
                           : row.uses_global_fallback
                             ? "Có"
                             : "Không",
                  ],
               ],
               report.class_selection,
            ),
      ) +
      panel(
         "Sweep ngưỡng confidence",
         table([field("threshold"), ...costFields.map(field)], report.sweep, {
            scrolling: true,
            label: "Kết quả sweep ngưỡng",
         }) +
            plots("calibration", report, [
               "plot-quality",
               "plot-cost",
               "plot-error",
               "plot-class",
            ]),
      ) +
      panel(
         "Tải artifact Calibration",
         links("calibration", report, [
            "report",
            "sweep",
            "classes",
            "profile",
            "global-profile",
         ]),
      );
}

function renderBenchmark(report, target) {
   const rows = ["manual", "ai_assisted"].map((arm) =>
      report.rows.find((row) => row.arm === arm),
   );
   const [manual, assisted] = rows;
   const time = report.timing;
   const total = rows.every((row) => hasNumber(row.images))
      ? manual.images + assisted.images
      : null;
   const labels = {
      synthetic_rows: "dòng đánh dấu ước lượng",
      malformed_rows: "dòng sai định dạng",
      incomplete_rows: "dòng thiếu số đo",
      missing_images: "ảnh thiếu log",
   };
   const issues = Object.entries(labels)
      .filter(([key]) => time.issues[key] > 0)
      .map(([key, label]) => number(time.issues[key]) + " " + label)
      .join(" · ");
   const correction = report.correction;
   const initial = report.before_after.initial;
   const final = report.before_after.final;
   const hasTimeSaved = time.verified && hasNumber(time.time_saved_pct);
   const cvatTime = report.cvat_job_timing;
   const cvatReduction = cvatTime && Math.round(cvatTime.reduction_pct * 10) / 10;
   const cvatChange = cvatReduction > 0 ? "Giảm " : cvatReduction < 0 ? "Tăng " : "";
   const statusLabel =
      report.status === "pilot_only" ? "Pilot" : "Báo cáo đã lưu";
   target.innerHTML =
      cards([
         [
            "Manual F1",
            percent(manual.f1),
            number(manual.images) + " ảnh · " + statusLabel,
         ],
         [
            "AI-assisted F1",
            percent(assisted.f1),
            number(assisted.images) + " ảnh · " + statusLabel,
         ],
         ...(hasTimeSaved
            ? [["Time Saved", points(time.time_saved_pct), "Log thời gian gán nhãn"]]
            : []),
         ...(cvatTime
            ? [[
                 "Thời gian hoạt động CVAT đo ở cấp job",
                 cvatChange + points(Math.abs(cvatReduction)),
                 "Manual " + number(cvatTime.manual_seconds) + " giây · AI-assisted " +
                    number(cvatTime.ai_assisted_seconds) + " giây",
              ]]
            : []),
      ]) +
      '<div class="benchmark-layout">' +
      panel(
         "Chất lượng gán nhãn",
         compareChart(rows, ["precision", "recall", "f1"]),
      ) +
      '<section class="panel experiment"><h2>Trạng thái thử nghiệm</h2><dl><dt>Cỡ mẫu</dt><dd>' +
      esc(
         statusLabel +
            " · " +
            number(report.pairs) +
            " cặp / " +
            number(total) +
            " ảnh",
      ) +
      "</dd><dt>Ngưỡng ghép</dt><dd>IoU " +
      number(report.iou) +
      "</dd><dt>Correction Rate</dt><dd>" +
      points(correction?.correction_rate_pct) +
      '</dd><dt>Timing</dt><dd class="timing-status">' +
      (time.verified ? "Đã có log hợp lệ" : "Chưa xác minh") +
      "</dd></dl>" +
      '<p class="muted">' +
      esc(
         issues ||
            (time.verified
               ? "Timing lấy từ log của pilot."
               : "Thiếu số đo thời gian hợp lệ."),
      ) +
      "</p>" +
      (cvatTime
         ? '<p class="muted">Thời gian hoạt động CVAT lấy từ log cấp job trên hai nhóm ảnh pilot. ' +
           'Log ghi tổng thời gian thao tác và không tách thời gian review theo ảnh.</p>'
         : "") +
      links("benchmark", report, ["report", ...(cvatTime ? ["cvat-working-time"] : [])]) +
      "</section></div>" +
      panel(
         "Tải artifact Benchmark",
         links("benchmark", report, [
            "report",
            "comparison",
            "classes",
            "images",
            "correction",
         ]) +
            plots("benchmark", report, [
               "plot-quality",
               "plot-correction",
               "plot-before-after",
               ...(time.verified ? ["plot-timing"] : []),
            ]),
      );
}

const renderers = {
   evaluation: renderEvaluation,
   qa: renderQa,
   validation: renderValidation,
   calibration: renderCalibration,
   benchmark: renderBenchmark,
};

async function loadReport(kind) {
   const picker = $('[data-report="' + kind + '"]');
   const target = $("#report-" + kind);
   if (picker.dataset.initialized === "true") return;
   picker.dataset.initialized = "true";
   picker.innerHTML =
      "<h2>" +
      esc(titles[kind]) +
      '</h2><p class="muted">Đang đọc danh sách…</p>';
   target.innerHTML = "";
   try {
      catalog ??= api("/api/reports").catch((error) => {
         catalog = null;
         throw error;
      });
      const choices = (await catalog)[kind];
      if (!choices.length) {
         $(".muted", picker).textContent = "Chưa tìm thấy báo cáo đã lưu.";
         return;
      }
      picker.innerHTML =
         "<div><h2>" +
         esc(titles[kind]) +
         '</h2><p class="provenance"></p></div>' +
         '<label class="field">Nguồn báo cáo <select></select></label>' +
         '<dl class="report-metadata" aria-live="polite"></dl>' +
         '<details class="report-source"><summary>Đường dẫn báo cáo</summary><code></code></details>';
      const select = $("select", picker);
      const [latest, ...history] = choices;
      select.append(reportGroup("Báo cáo mới nhất", kind, [latest]));
      if (history.length)
         select.append(
            reportGroup(
               kind === "evaluation" ? "Lịch sử đánh giá" : "Lịch sử báo cáo",
               kind,
               history,
            ),
         );
      select.value = latest.id;
      const scope = kind === "evaluation" ? $("#evaluation-scope") : null;
      const size = scope?.querySelector("#evaluation-image-count");
      let request = 0;
      async function selectReport(imageLimit) {
         const mark = ++request;
         const choice = choices.find((row) => row.id === select.value);
         renderReportSource(picker, choice);
         const recalculate = imageLimit !== undefined;
         if (scope) {
            $("button", scope).disabled = true;
            if (!recalculate) scope.hidden = true;
         }
         target.innerHTML = notice(
            recalculate
               ? "Đang tính lại kết quả cho số ảnh đã chọn…"
               : "Đang đọc báo cáo đã lưu…",
         );
         try {
            const data = await api(
               reportUrl(kind, choice.id) +
                  (recalculate ? "?image_limit=" + imageLimit : ""),
            );
            if (mark !== request) return;
            if (scope && hasNumber(data.cohort_size) && data.cohort_size > 0) {
               scope.hidden = false;
               size.max = data.cohort_size;
               size.value = data.total_images;
               size.disabled = !data.can_select_images;
               $("#evaluation-scope-help").textContent = data.can_select_images
                  ? "Nguồn này có " +
                    number(data.cohort_size) +
                    " ảnh. Dashboard chọn ảnh đầu tiên theo thứ tự tên."
                  : "Nguồn này có " +
                    number(data.cohort_size) +
                    " ảnh. Cần prediction và ground truth gốc để đổi số ảnh.";
            }
            renderers[kind](data, target);
         } catch (error) {
            if (mark === request)
               target.innerHTML = notice(error.message, "error");
         } finally {
            if (scope && mark === request)
               $("button", scope).disabled = size.disabled;
         }
      }
      select.addEventListener("change", () => selectReport());
      scope?.addEventListener("submit", (event) => {
         event.preventDefault();
         if (scope.reportValidity()) selectReport(size.valueAsNumber);
      });
      await selectReport();
   } catch (error) {
      delete picker.dataset.initialized;
      target.innerHTML = notice(error.message, "error");
      picker.innerHTML =
         "<h2>" +
         esc(titles[kind]) +
         '</h2><p class="muted">Không đọc được danh sách báo cáo.</p>';
   }
}

let datasetLoaded = false;

async function loadDataset() {
   if (datasetLoaded) return;
   datasetLoaded = true;
   const target = $("#dataset-content");
   target.className = "stack";
   target.innerHTML = notice("Đang đọc taxonomy…");
   try {
      const data = await api("/api/taxonomy");
      target.innerHTML =
         panel(
            "Ánh xạ " + data.source_dataset + " và " + data.model_taxonomy,
            context(data.source, data.model_family) +
               table(
                  [
                     ["Lớp BDD100K", (row) => row.bdd_name],
                     ["Project ID", (row) => number(row.project_id)],
                     ["Lớp COCO", (row) => row.model_name],
                     ["COCO ID", (row) => number(row.model_id)],
                  ],
                  data.classes,
               ) +
               notice(
                  "Ngoài phạm vi gán nhãn V1 · " + data.out_of_scope.join(", "),
                  "warning",
               ),
         ) +
         panel(
            "Phân bố ground truth",
            data.statistics_source
               ? context(data.statistics_source) +
                    '<label class="field">Split <select id="dataset-split"></select></label><div id="split-content"></div>'
               : notice("Chưa có báo cáo thống kê đã lưu."),
         );
      const split = $("#dataset-split");
      if (!split) return;
      Object.keys(data.splits).forEach((key) =>
         split.add(new Option(key, key)),
      );
      function renderSplit() {
         const row = data.splits[split.value];
         $("#split-content").innerHTML = row
            ? context(
                 row.label_file,
                 number(row.records) + " ảnh trong tập nhãn",
                 number(row.records_with_local_image) + " ảnh khớp trên đĩa",
                 number(row.bbox_total) + " bbox",
              ) +
              table(
                 [
                    ["Lớp", (item) => item.bdd_name],
                    [
                       "Ánh xạ",
                       (item) =>
                          item.status === "MAPPED"
                             ? "Trong phạm vi"
                             : item.status === "OUT_OF_SCOPE"
                               ? "Ngoài phạm vi"
                               : item.status,
                    ],
                    ["Số bbox GT", (item) => number(item.bbox_count)],
                 ],
                 row.classes,
              )
            : notice("Chưa có split được thống kê.");
      }
      split.addEventListener("change", renderSplit);
      renderSplit();
   } catch (error) {
      datasetLoaded = false;
      target.innerHTML = notice(error.message, "error");
   }
}

export function showReports(
   page,
   runId,
   evaluationView,
   image,
   compareGroundTruth,
) {
   if (page === "evaluation") {
      const view = showEvaluation(
         runId,
         evaluationView,
         image,
         compareGroundTruth,
      );
      if (view === "baseline") return loadReport("evaluation");
      if (view === "visual" && !runId) return loadReport("qa");
      return;
   }
   leaveEvaluation();
   if (page === "dataset") return loadDataset();
   const views = {
      calibration: ["validation", "calibration"],
      benchmark: ["benchmark"],
   };
   return Promise.all((views[page] || []).map(loadReport));
}
