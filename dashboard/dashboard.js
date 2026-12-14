import {
   $,
   $$,
   api,
   cards,
   download,
   escapeHtml as esc,
   hasNumber,
   message,
   notice,
   number,
   percent,
   seconds,
   table,
} from "./dashboard-ui.js";
import { showReports } from "./dashboard-reports.js?v=cvat-job-time-card";
import { updateEvaluationRuns } from "./dashboard-evaluation.js?v=run-ground-truth-chart";
import { updateReviewRuns } from "./dashboard-cvat-review.js?v=cvat-workflow";

const form = $("#run-form");
const runDialog = $("#run-dialog");
const source = $("#source");
const limit = $("#image-limit");
const send = $("#send");
const start = $("#start");
const runList = $("#run-list");
const runsSearch = $("#runs-search");
const runsStatus = $("#runs-status");
const runsSort = $("#runs-sort");
const runsTabs = $("#runs-tabs");
const runsTabButtons = $$('[role="tab"]', runsTabs);
const runsPredictions = $("#runs-predictions");
const historyResult = $("#history-result");
const detail = $("#run-detail");
const runPreview = $("#run-preview");
const cvatRun = $("#cvat-run");
const preview = $("#preview");
const previewExpand = $("#preview-expand");
const previewModal = $("#preview-modal");
const classFilter = $("#class-filter");
const bounds = $("#toggle-boxes");
const labels = $("#toggle-labels");
const pipelineLabels = {
   queued: "Đang chờ",
   running: "Đang tạo nhãn",
   done: "Hoàn thành",
   partial: "Hoàn thành một phần",
   failed: "Thất bại",
};
const cvatLabels = {
   idle: "Chưa gửi",
   queued: "Chờ gửi",
   uploading: "Đang tải ảnh",
   importing: "Đang nhập pre-label vào CVAT",
   ready: "Sẵn sàng trên CVAT",
   failed: "Lỗi gửi CVAT",
};
const colors = [
   "#63e3a6",
   "#f3ca70",
   "#65cef3",
   "#f893cd",
   "#9e9bff",
   "#f39b72",
   "#b7e16b",
   "#f1e478",
];
const date = new Intl.DateTimeFormat("vi-VN", {
   dateStyle: "short",
   timeStyle: "short",
});
const svgNamespace = "http://www.w3.org/2000/svg";
let settings;
let runs = [];
let runsLoaded = false;
let selected = sessionStorage.getItem("yolo.dashboard.run");
let inferenceRunId = sessionStorage.getItem("yolo.dashboard.inference-run");
let page = "";
let runSequence = 0;
let galleryFor;
let gallerySequence = 0;
let imageSequence = 0;
let gallery = [];
let galleryOffset = 0;
let galleryCount = 0;
let galleryPageSize = 0;
let galleryLoading = false;
let imageResult;
let imageIndex = 0;
let detailState;
let historyDetailState;
let historyRunId;
let historyTab = "runs-overview";
let historyError = "";
let historyLogRequest;
let historyLogKey;
let retryPrediction;
let cvatRouteRunId;
let cvatState;
let cvatOptionsState;
let cvatExportState;
let cvatSendError;
let submitting = false;
let sendingRunId;

const runPath = (id) => "/api/runs/" + encodeURIComponent(id);
const deviceName = (device) =>
   /^\d+$/.test(device) ? "GPU " + device : device?.toUpperCase() || "N/A";
const status = (key, labelsByState) =>
   '<span class="pill ' +
   esc(key) +
   '">' +
   esc(labelsByState[key] || "Không rõ") +
   "</span>";
const logLink = (run) =>
   '<a class="button" href="' +
   runPath(run.id) +
   '/log" target="_blank" rel="noopener">Nhật ký ↗</a>';
const hasResults = (run) =>
   ["done", "partial"].includes(run?.status) && Boolean(run.summary);

function changePage() {
   const [hash, query] = location.hash.slice(1).split("?", 2);
   const params = new URLSearchParams(query);
   const runId = params.get("run");
   const previous = page;
   page = $('[data-page-link="' + CSS.escape(hash) + '"]') ? hash : "overview";
   if (previous !== page) closePreviewFullscreen();
   if (page !== "inference" && runDialog.open) runDialog.close();
   for (const section of $$("[data-page]"))
      section.hidden = section.dataset.page !== page;
   for (const link of $$("[data-page-link]")) {
      if (link.dataset.pageLink === page)
         link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
   }
   const heading = $('[data-page="' + page + '"] h1');
   document.title = heading.textContent + " · YOLO Pre-Annotation";
   cvatRouteRunId = page === "cvat" ? runId : null;
   if (page === "inference" && previous !== page) {
      $("#inference-results").append(runPreview);
      $("#detection-panel").before(detail);
   } else if (page === "runs" && previous !== page) {
      $("#inference-results").append(detail);
      $("#runs-retry-predictions").before(runPreview);
      renderList();
   }
   if (page === "inference") renderRunResult();
   if (page === "runs") renderHistoryDetail();
   if (
      previous &&
      previous !== page &&
      hash !== "main"
   ) {
      window.scrollTo(0, 0);
      heading.focus({ preventScroll: true });
   }
   if (page === "cvat") renderCvat();
   showReports(page, runId, params.get("view"), params.get("image"), params.get("gt") === "1");
}

function overview() {
   const model = settings?.model;
   const done = runs.filter((run) => run.status === "done").length;
   const failed = runs.filter((run) => run.status === "failed").length;
   const partial = runs.filter((run) => run.status === "partial").length;
   const active = runs.length - done - failed - partial;
   const sources = settings?.sources.map((row) => row.label).join(" · ");
   $("#overview-metrics").innerHTML = cards([
      [
         "Model đang cấu hình",
         model?.family || "N/A",
         model
            ? model.weights +
              (model.weights_present ? "" : " · Thiếu checkpoint")
            : "Đang đọc cấu hình",
      ],
      [
         "Lớp mục tiêu",
         number(settings?.class_count),
         settings?.dataset || "Taxonomy",
      ],
      [
         "Lần chạy hoàn tất",
         runsLoaded ? number(done) : "N/A",
         runsLoaded
            ? number(partial) +
              " một phần · " +
              number(failed) +
              " lỗi · " +
              number(active) +
              " đang chờ hoặc chạy"
            : "Đang đọc lịch sử",
      ],
   ]);
   $("#overview-status").innerHTML = [
      [
         "Nguồn ảnh",
         sources ||
            (settings
               ? "Chưa tìm thấy nguồn ảnh khả dụng"
               : "Đang đọc cấu hình"),
      ],
      [
         "CVAT",
         settings
            ? settings.cvat_configured
               ? "Đã cấu hình API"
               : "Chưa cấu hình token"
            : "Đang đọc cấu hình",
      ],
   ]
      .map(
         ([label, value]) =>
            "<div><dt>" + label + "</dt><dd>" + esc(value) + "</dd></div>",
      )
      .join("");
}

function updateSelection(clamp = false) {
   if (!settings) return 0;
   const { processing, model } = settings;
   const dataset = settings.sources.find((item) => item.id === source.value);
   const available = dataset?.image_count ?? 0;
   const all = form.elements.scope.value === "all";
   limit.max = available;
   if (clamp && Number(limit.value) > available) limit.value = available || "";
   limit.disabled = all || !available;
   $("#partial-options").hidden = all;
   // $("#source-info").textContent = dataset
   //    ? number(available) +
   //      " ảnh có sẵn · " +
   //      (dataset.ground_truth_available ? "Có nhãn gốc" : "Chưa có nhãn gốc")
   //    : "Chưa có nguồn ảnh khả dụng.";
   const count = all ? available : limit.valueAsNumber;
   const validCount =
      Number.isInteger(count) && count >= 1 && count <= available;
   const profile = processing.profiles.find(
      (item) => item.id === $("#confidence-profile").value,
   );
   const random = $("#sampling").value === "random";
   $("#seed-option").hidden = !random;
   $("#random-seed").disabled = !random;
   const custom = profile?.id === "custom";
   $("#confidence-option").hidden = !custom;
   $("#custom-confidence").disabled = !custom;
   const cvatFits = validCount && count <= processing.cvat_task_image_limit;
   send.disabled = !settings.cvat_configured || !cvatFits;
   if (send.disabled) send.checked = false;
   $("#send-help").textContent = !settings.cvat_configured
      ? "Chưa cấu hình CVAT API."
      : !cvatFits
        ? "Mỗi task nhận tối đa " +
          number(processing.cvat_task_image_limit) +
          " ảnh. Lượt lớn có thể tải gói CVAT theo phần."
        : "";
   $("#send-help").hidden = !$("#send-help").textContent;
   $("#model-config").innerHTML = [
      ["Số ảnh cần xử lý", validCount ? number(count) : "—"],
      ["Model", $("#workspace-name").textContent],
      ["Cấu hình", profile?.label || "Chưa khả dụng"],
   ]
      .map(
         ([label, value]) =>
            "<div><dt>" + label + "</dt><dd>" + esc(value) + "</dd></div>",
      )
      .join("");
   start.disabled =
      submitting || !validCount || !model.weights_present || !profile;
   return validCount ? count : 0;
}

function renderConfig(data) {
   settings = {
      ...data,
      sources: data.sources.filter((item) => item.available),
   };
   const { model, processing } = data;
   $("#workspace-name").textContent =
      model.weights?.replace(/\.pt$/i, "").replace(/^yolo/i, "YOLO") ||
      model.family;
   $("#workspace-classes").textContent =
      number(data.class_count) + " lớp mục tiêu";
   for (const item of settings.sources)
      source.add(new Option(item.label, item.id));
   if (!settings.sources.length)
      source.add(new Option("Chưa có nguồn ảnh", ""));
   limit.value = processing.default_image_limit;
   $("#random-seed").value = processing.random_seed;
   $("#chunk-size").value = processing.default_chunk_size;
   $("#chunk-size").max = processing.max_chunk_size;
   $("#custom-confidence").value = processing.baseline_confidence;
   $("#confidence-profile").replaceChildren(
      ...processing.profiles.map(
         (profile) => new Option(profile.label, profile.id),
      ),
   );
   $("#confidence-profile").value = model.confidence ? "per_class" : "baseline";
   $("#batch-size").replaceChildren(
      ...processing.batch_sizes.map((size) => new Option(number(size), size)),
   );
   $("#batch-size").value = processing.default_batch_size;
   $("#inference-imgsz").replaceChildren(
      ...processing.image_sizes.map(
         (size) => new Option(number(size) + " px", size),
      ),
   );
   $("#inference-imgsz").value = processing.default_imgsz;
   if (!["auto", "cpu"].includes(model.device))
      $("#inference-device").add(
         new Option(deviceName(model.device), model.device),
      );
   $("#inference-device").value = model.device;
   updateSelection(true);
   message(
      "#form-error",
      !source.value
         ? "Chưa có nguồn ảnh. Cấu hình thư mục bằng DASHBOARD_IMAGES_DIR."
         : !model.weights_present
           ? "Thiếu checkpoint cục bộ " + model.weights + "."
           : !model.confidence
             ? "Thiếu cấu hình theo lớp. Hiện đang chọn cấu hình Baseline."
             : "",
      "error",
   );
   renderCvatConnection(data.cvat_configured);
   overview();
   if (page === "cvat") renderCvat();
}

function setSelected(id) {
   selected = id;
   if (id) sessionStorage.setItem("yolo.dashboard.run", id);
   else sessionStorage.removeItem("yolo.dashboard.run");
}

function processedImages(run) {
   return run.summary?.images_processed ?? run.progress?.processed;
}

function boxCount(run) {
   return run.summary?.total_predictions ?? run.progress?.bounding_boxes;
}

function formatRunDate(run) {
   const timestamp = new Date(run.created_at);
   return Number.isNaN(timestamp.valueOf())
      ? "—"
      : '<time datetime="' + esc(run.created_at) + '">' + date.format(timestamp) + "</time>";
}

function renderRunsStats() {
   const stats = $("#runs-stats");
   stats.hidden = !runsLoaded;
   if (!runsLoaded) return;
   const counts = new Map();
   for (const run of runs) counts.set(run.status, (counts.get(run.status) ?? 0) + 1);
   const count = (key) => counts.get(key) ?? 0;
   stats.innerHTML = [
      ["total", "Tổng lượt chạy", runs.length],
      ["active", "Đang chờ / chạy", count("queued") + count("running")],
      ["done", pipelineLabels.done, count("done")],
      ["partial", pipelineLabels.partial, count("partial")],
      ["failed", pipelineLabels.failed, count("failed")],
   ].map(([tone, label, value]) =>
      `<div class="runs-stat ${tone}"><dt>${esc(label)}</dt><dd>${number(value)}</dd></div>`,
   ).join("");
}

const runsCollator = new Intl.Collator("vi", { numeric: true, sensitivity: "base" });
function compareDescendingNumbers(a, b) {
   if (!hasNumber(a)) return hasNumber(b) ? 1 : 0;
   return hasNumber(b) ? b - a : -1;
}
const newestRun = (a, b) => compareDescendingNumbers(Date.parse(a.created_at), Date.parse(b.created_at));
const runsComparators = {
   newest: newestRun,
   oldest: (a, b) => compareDescendingNumbers(-Date.parse(a.created_at), -Date.parse(b.created_at)),
   name: (a, b) => runsCollator.compare(a.name, b.name),
   images: (a, b) => compareDescendingNumbers(processedImages(a), processedImages(b)),
   boxes: (a, b) => compareDescendingNumbers(boxCount(a), boxCount(b)),
};

function renderList() {
   const focusedId = document.activeElement?.dataset.run;
   runList.setAttribute("aria-busy", String(!runsLoaded && !historyError));
   if (!runsLoaded) {
      runList.innerHTML = historyError ? "" : notice("Đang đọc lịch sử chạy…");
      return;
   }
   const query = runsSearch.value.trim().toLocaleLowerCase("vi");
   const state = runsStatus.value;
   const compare = runsComparators[runsSort.value] ?? newestRun;
   const visible = runs.filter((run) =>
      (!state || state === run.status) &&
      [run.name, run.id, run.source_label].some((value) =>
         String(value ?? "").toLocaleLowerCase("vi").includes(query),
      ),
   ).sort((a, b) => compare(a, b) || newestRun(a, b));
   const count = `${number(visible.length)} / ${number(runs.length)} lượt chạy`;
   if ($("#run-count").textContent !== count) $("#run-count").textContent = count;
   if (!visible.length) {
      runList.innerHTML = notice(runs.length
         ? "Không có lượt chạy khớp bộ lọc."
         : "Chưa có lượt chạy nào.");
      return;
   }
   const previousTable = $(".runs-table-wrap", runList);
   const scrollLeft = previousTable?.scrollLeft ?? 0;
   const scrollTop = previousTable?.scrollTop ?? 0;
   const tableFocused = previousTable && previousTable === document.activeElement;
   runList.innerHTML = `
      <div class="table-wrap scrolling runs-table-wrap" tabindex="0" role="region" aria-label="Bảng lịch sử chạy">
         <table class="runs-table">
            <thead><tr>
               <th scope="col">Lượt chạy</th><th scope="col">Nguồn</th>
               <th scope="col">Thời điểm tạo</th><th scope="col">Trạng thái</th>
               <th scope="col" class="runs-numeric">Ảnh đã xử lý</th><th scope="col" class="runs-numeric">BBox</th>
            </tr></thead>
            <tbody>${visible.map((run) => `
               <tr data-selected="${run.id === selected}">
                  <th scope="row"><button type="button" class="runs-select" data-run="${esc(run.id)}"
                     aria-pressed="${run.id === selected}" aria-controls="history-result">
                     <strong>${esc(run.name)}</strong><code>${esc(run.id)}</code>
                  </button></th>
                  <td>${esc(run.source_label ?? "—")}</td><td>${formatRunDate(run)}</td>
                  <td>${status(run.status, pipelineLabels)}</td>
                  <td class="runs-numeric">${number(processedImages(run))}</td>
                  <td class="runs-numeric">${number(boxCount(run))}</td>
               </tr>`).join("")}</tbody>
         </table>
      </div>`;
   const currentTable = $(".runs-table-wrap", runList);
   currentTable.scrollTo(scrollLeft, scrollTop);
   if (tableFocused) currentTable.focus({ preventScroll: true });
   if (focusedId)
      $$("[data-run]", runList).find((button) => button.dataset.run === focusedId)
         ?.focus({ preventScroll: true });
}

function runProgress(run) {
   const progress = run.progress;
   if (!progress) return "";
   const {
      total,
      processed,
      failed,
      remaining,
      bounding_boxes,
      elapsed_seconds,
   } = progress;
   const count = processed + failed;
   return (
      '<div class="run-progress"><strong>' +
      number(count) +
      " / " +
      number(total) +
      " ảnh · " +
      percent(count / total) +
      '</strong><progress aria-label="Tiến độ xử lý ảnh" max="' +
      total +
      '" value="' +
      count +
      '"></progress><span class="muted">' +
      number(processed) +
      " thành công · " +
      number(failed) +
      " lỗi · " +
      number(remaining) +
      " chưa xử lý · " +
      number(bounding_boxes) +
      " bbox · " +
      seconds(elapsed_seconds) +
      "</span></div>"
   );
}

function runConfiguration(processing) {
   if (!processing) return "";
   const { confidence } = processing;
   const thresholds =
      confidence.mode === "per_class"
         ? Object.entries(confidence.per_class).map(
              ([name, value]) => name + " " + percent(value),
           )
         : ["Confidence " + percent(confidence.global_threshold)];
   return (
      '<details class="distribution"><summary>Cấu hình đã dùng</summary><div>' +
      [
         processing.weights_name,
         processing.confidence_label,
         number(processing.chunk_size) + " ảnh/lô",
         "YOLO batch " + number(processing.batch_size),
         number(processing.imgsz) + " px",
         processing.sampling === "random"
            ? "Ngẫu nhiên · seed " + processing.seed
            : "Theo thứ tự tên ảnh",
         ...thresholds,
      ]
         .filter(Boolean)
         .map((value) => "<span>" + esc(value) + "</span>")
         .join("") +
      "</div></details>"
   );
}

function runData(items) {
   return '<dl class="runs-data">' + items.map(([label, value]) =>
      `<div><dt>${esc(label)}</dt><dd>${esc(value)}</dd></div>`,
   ).join("") + "</dl>";
}

function renderHistoryOverview(run) {
   const summary = run.summary;
   const stats = [
      ["Ảnh yêu cầu", number(run.image_limit)],
      ["Ảnh thành công", number(processedImages(run))],
      ["Ảnh lỗi", number(run.progress?.failed)],
      ["BBox", number(boxCount(run))],
      ["Ảnh không có BBox", number(summary?.images_without_predictions)],
      ["Thời gian inference", seconds(summary?.wall_time_seconds)],
      ["Thiết bị thực tế", deviceName(summary?.device)],
   ];
   const actions = hasResults(run) ? '<div class="actions">' +
      download(runPath(run.id) + "/export?kind=labels", "Tải nhãn YOLO") +
      '<a class="button" href="#cvat?run=' + encodeURIComponent(run.id) + '">Xuất nhãn &amp; CVAT</a></div>' : "";
   return runData(stats) + runProgress(run) +
      (run.error ? notice(run.error, "error") : "") + actions;
}

function renderHistoryClasses(run) {
   const rows = (run.summary?.classes ?? []).filter((row) =>
      typeof row.bdd_name === "string" && hasNumber(row.predictions) && row.predictions >= 0,
   ).sort((a, b) => b.predictions - a.predictions);
   if (!rows.length) return notice("Chưa có dữ liệu phân bố lớp cho lượt này.");
   const max = Math.max(1, rows[0].predictions);
   return '<h3>Số BBox theo lớp</h3><ul class="runs-distribution">' + rows.map((row) =>
      `<li><div><span>${esc(row.bdd_name)}</span><strong>${number(row.predictions)}</strong></div>
         <progress aria-hidden="true" max="${max}" value="${row.predictions}"></progress></li>`,
   ).join("") + "</ul>";
}

function renderHistoryConfiguration(run) {
   const processing = run.processing;
   if (!processing) return notice("Lượt này không có bản lưu cấu hình.");
   const confidence = processing.confidence;
   const fields = [
      ["Checkpoint", processing.weights_name],
      ["Profile confidence", processing.confidence_label ?? processing.confidence_profile],
      ["Ngưỡng confidence mặc định", hasNumber(confidence?.global_threshold) ? percent(confidence.global_threshold) : null],
      ["Ảnh mỗi lô", processing.chunk_size],
      ["YOLO batch", processing.batch_size],
      ["Kích thước ảnh", processing.imgsz],
      ["Thiết bị đã chọn", processing.device],
      ["Tập dữ liệu", processing.dataset_split],
      ["Phạm vi", { partial: "Một phần", all: "Toàn bộ" }[processing.scope] ?? processing.scope],
      ["Lấy mẫu", { random: "Ngẫu nhiên", first: "Theo thứ tự tên ảnh" }[processing.sampling] ?? processing.sampling],
      ["Seed", processing.seed],
   ].filter(([, value]) => value != null);
   const thresholds = Object.entries(confidence?.per_class ?? {})
      .filter(([, value]) => hasNumber(value))
      .map(([label, value]) => [label, percent(value)]);
   return (fields.length ? runData(fields) : notice("Lượt này không có bản lưu cấu hình.")) +
      (thresholds.length ? '<h3>Ngưỡng theo lớp</h3>' + runData(thresholds) : "");
}

function resetHistoryLog() {
   historyLogRequest?.abort();
   historyLogRequest = undefined;
   historyLogKey = undefined;
   const log = $("#runs-log-content");
   log.hidden = true;
   log.textContent = "";
   message("#runs-log-message", "");
}

async function loadHistoryLog(run, retry = false) {
   const key = run.id + ":" + run.status;
   if (!retry && historyLogKey === key) return;
   resetHistoryLog();
   historyLogKey = key;
   const open = $("#runs-open-log");
   const refresh = $("#runs-refresh-log");
   open.hidden = refresh.disabled = run.status === "queued";
   if (run.status === "queued") {
      open.removeAttribute("href");
      message("#runs-log-message", "Nhật ký sẽ có khi lượt bắt đầu xử lý.");
      return;
   }

   const path = runPath(run.id) + "/log";
   open.href = path;
   const request = new AbortController();
   historyLogRequest = request;
   message("#runs-log-message", "Đang đọc nhật ký…");
   try {
      const response = await fetch(path, { cache: "no-store", signal: request.signal });
      if (response.status === 404) {
         if (historyLogRequest === request)
            message("#runs-log-message", "Lượt này chưa có nhật ký inference.");
         return;
      }
      if (!response.ok) throw new Error("HTTP " + response.status);
      const content = await response.text();
      if (historyLogRequest !== request) return;
      const log = $("#runs-log-content");
      log.textContent = content;
      log.scrollTop = 0;
      log.hidden = !content.trim();
      message("#runs-log-message", log.hidden ? "Nhật ký trống." : "");
   } catch (error) {
      if (historyLogRequest === request)
         message("#runs-log-message", "Không đọc được nhật ký. " + error.message, "error");
   } finally {
      if (historyLogRequest === request) historyLogRequest = undefined;
   }
}

function setHistoryTab(id) {
   historyTab = id;
   if (id !== "runs-predictions") closePreviewFullscreen();
   for (const tab of runsTabButtons) {
      const target = tab.getAttribute("aria-controls");
      const active = target === id;
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
      document.getElementById(target).hidden = !active;
   }
}

function renderHistoryDetail() {
   const run = runs.find((item) => item.id === selected);
   historyResult.hidden = !run;
   if (historyRunId !== run?.id) {
      historyRunId = run?.id;
      resetHistoryLog();
      setHistoryTab("runs-overview");
   }
   const state = JSON.stringify(run);
   if (state !== historyDetailState) {
      historyDetailState = state;
      if (run) {
         const heading = $("#runs-detail-title");
         if (heading) heading.textContent = run.name;
         else $("#runs-detail-header").innerHTML =
            '<h2 class="run-name" id="runs-detail-title" tabindex="-1">' + esc(run.name) + "</h2>";
         $("#runs-overview").innerHTML = renderHistoryOverview(run);
         $("#runs-classes").innerHTML = renderHistoryClasses(run);
         $("#runs-configuration").innerHTML = renderHistoryConfiguration(run);
         const metadata = $("#runs-detail-meta") ?? document.createElement("div");
         metadata.id = "runs-detail-meta";
         metadata.className = "section-header";
         metadata.innerHTML = '<p class="muted">' + esc(run.source_label ?? "—") +
            ' · <code>' + esc(run.id) + '</code> · ' + formatRunDate(run) + "</p>" +
            status(run.status, pipelineLabels);
         $("#runs-detail-header").append(metadata);
         $("#run-announcement").textContent = run.name + ". " + pipelineLabels[run.status] + ".";
      }
   }
   const predictionsMessage = run && !hasResults(run)
      ? ["queued", "running"].includes(run.status)
         ? "Ảnh và detections sẽ có khi lượt xử lý kết thúc."
         : "Lượt này không có kết quả nhận diện để hiển thị."
      : "";
   if ($("#runs-predictions-message").textContent !== predictionsMessage)
      message("#runs-predictions-message", predictionsMessage);
   renderRunGallery(run, historyTab === "runs-predictions");
   if (run && historyTab === "runs-logs") loadHistoryLog(run);
}

function renderRunResult() {
   const run = runs.find((item) => item.id === inferenceRunId);
   const state = JSON.stringify([runsLoaded, run]);
   if (state !== detailState) {
      detailState = state;
      if (!run) {
         detail.innerHTML = notice(
            !runsLoaded
               ? "Đang đọc kết quả…"
               : "Chạy một lô ảnh để xem kết quả tại đây.",
         );
      } else {
         const summary = run.summary;
         detail.innerHTML =
            '<div class="section-header"><h2 class="run-name">' +
            esc(run.name) +
            "</h2>" +
            status(run.status, pipelineLabels) +
            '</div><p class="muted">' +
            esc(run.source_label) +
            " · <code>" +
            esc(run.id) +
            "</code></p>" +
            runProgress(run) +
            (summary
               ? '<div class="run-summary">' +
                 [
                    ["Ảnh yêu cầu", number(run.image_limit)],
                    ["Ảnh thành công", number(summary.images_processed)],
                    ["Ảnh thất bại", number(run.progress?.failed)],
                    ["BBox", number(summary.total_predictions)],
                    [
                       "Ảnh không có bbox",
                       number(summary.images_without_predictions),
                    ],
                    ["Inference", seconds(summary.wall_time_seconds)],
                    ["Device", deviceName(summary.device)],
                 ]
                    .map(
                       ([label, value]) =>
                          "<span>" +
                          label +
                          " <strong>" +
                          esc(value) +
                          "</strong></span>",
                    )
                    .join("") +
                 "</div>" +
                 '<details class="distribution"><summary>Bbox theo lớp</summary><div>' +
                 summary.classes
                    .map(
                       (row) =>
                          "<span>" +
                          esc(row.bdd_name) +
                          " <strong>" +
                          number(row.predictions) +
                          "</strong></span>",
                    )
                    .join("") +
                 "</div></details>"
               : "") +
            runConfiguration(run.processing) +
            (run.error ? notice(run.error, "error") : "") +
            '<div class="actions">' +
            (run.status !== "queued" ? logLink(run) : "") +
            (hasResults(run)
               ? download(
                    runPath(run.id) + "/export?kind=labels",
                    "Tải nhãn YOLO",
                 ) +
                 '<a class="button" href="#cvat" data-export-run="' +
                 esc(run.id) +
                 '">Xuất nhãn &amp; CVAT</a>'
               : "") +
            "</div>";
         const announcement =
            run.name + ". " + pipelineLabels[run.status] + ".";
         if ($("#run-announcement").textContent !== announcement)
            $("#run-announcement").textContent = announcement;
      }
   }
   renderRunGallery(run);
}

function renderRunGallery(run, visible = true) {
   const id = hasResults(run) ? run.id : undefined;
   if (!id || galleryFor !== id) {
      galleryFor = undefined;
      galleryLoading = false;
      ++gallerySequence;
      ++imageSequence;
      $("#gallery").hidden = true;
      $("#detection-panel").hidden = true;
      setPredictionRetry();
   }
   if (visible && id && galleryFor !== id) loadGallery(id);
}

function renderCvatConnection(configured) {
   const connection = $("#connection");
   connection.className = "pill " + (configured === true ? "done" : configured === false ? "partial" : "failed");
   connection.textContent = configured === true ? "API CVAT đã cấu hình"
      : configured === false ? "API CVAT chưa cấu hình" : "Lỗi đọc cấu hình CVAT";
   const detail = $("#connection-detail");
   detail.hidden = configured === true;
   detail.textContent = configured === false
      ? "Đặt CVAT_ACCESS_TOKEN và CVAT_SERVER_URL trong .env rồi khởi động lại dashboard."
      : configured === true ? "" : "Tải lại trang để thử đọc cấu hình.";
}

function renderCvat() {
   const completed = runs.filter(hasResults);
   updateReviewRuns(completed, settings?.cvat_configured);
   const requested = cvatRouteRunId && completed.find((item) => item.id === cvatRouteRunId);
   const run = cvatRouteRunId ? requested : completed.find((item) => item.id === selected) || completed[0];
   if (requested && requested.id !== selected) setSelected(requested.id);

   const optionsState = JSON.stringify([completed.map(({ id, name }) => [id, name]), Boolean(run), runsLoaded]);
   if (optionsState !== cvatOptionsState) {
      cvatOptionsState = optionsState;
      const placeholder = runsLoaded ? "Chọn lượt chạy có kết quả" : "Đang đọc lịch sử chạy…";
      cvatRun.replaceChildren(
         ...(!run ? [new Option(placeholder, "")] : []),
         ...completed.map((item) => new Option(item.name + " · " + item.id.slice(0, 8), item.id)),
      );
      cvatRun.disabled = !completed.length;
   }
   if (cvatRun.value !== (run?.id ?? "")) cvatRun.value = run?.id ?? "";

   const unavailable = cvatRouteRunId && runsLoaded && !requested;
   const listMessage = historyError || (unavailable ? "Không tìm thấy kết quả cho Run ID " + cvatRouteRunId + "."
      : !runsLoaded ? "Đang đọc lịch sử chạy…"
      : !completed.length ? "Chưa có lượt chạy có kết quả để chọn." : "");
   if ($("#cvat-run-message").textContent !== listMessage)
      message("#cvat-run-message", listMessage, historyError || unavailable ? "error" : "");

   const taskLimit = settings?.processing.cvat_task_image_limit;
   const parts = taskLimit && run ? Math.max(1, Math.ceil(run.summary.images_processed / taskLimit)) : 1;
   renderCvatExport(run, parts, unavailable);
   const requestError = run && cvatSendError?.id === run.id ? cvatSendError.message : "";
   if ($("#cvat-error").textContent !== requestError) message("#cvat-error", requestError, "error");

   const state = JSON.stringify([run, parts, taskLimit, settings?.cvat_configured, sendingRunId]);
   if (state === cvatState) return;
   cvatState = state;
   renderCvatRunInfo(run);
   renderCvatTransfer(run, parts, taskLimit);
}

function renderCvatRunInfo(run) {
   const info = $("#cvat-run-info");
   info.hidden = !run;
   if (!run) return;
   info.innerHTML = `
      <div class="cvat-full-row"><dt>Run ID</dt><dd><code>${esc(run.id)}</code></dd></div>
      <div class="cvat-full-row"><dt>Dataset / nguồn</dt><dd>${esc(run.source_label ?? "N/A")}</dd></div>
      <div><dt>Ảnh đã xử lý</dt><dd>${number(run.summary.images_processed)}</dd></div>
      <div><dt>Tổng BBox</dt><dd>${number(run.summary.total_predictions)}</dd></div>`;
}

function renderCvatTransfer(run, parts, taskLimit) {
   const actions = $("#cvat-actions");
   if (!run) {
      actions.replaceChildren();
      return;
   }
   const focused = document.activeElement?.id === "submit-cvat";
   const url = run.cvat_status === "ready" ? safeCvatUrl(run.cvat_url) : null;
   const actionable = parts <= 1 && ["idle", "failed"].includes(run.cvat_status);
   const busy = sendingRunId === run.id;
   const actionLabel = busy ? "Đang gửi yêu cầu…" : run.cvat_status === "failed" ? "Thử gửi lại" : "Gửi sang CVAT";
   const action = url
      ? '<a class="button primary" href="' + esc(url) + '" target="_blank" rel="noopener noreferrer">Mở task trong CVAT ↗</a>'
      : actionable
        ? `<button id="submit-cvat" class="button primary" type="button"${!settings?.cvat_configured || sendingRunId ? " disabled" : ""}>${actionLabel}</button>`
        : "";
   actions.innerHTML = `
      <div class="actions">
         <div><p class="muted">Trạng thái gửi CVAT</p>${status(run.cvat_status, cvatLabels)}</div>
         ${action}
      </div>
      ${parts > 1 ? notice("Một task CVAT nhận tối đa " + number(taskLimit) + " ảnh. Tải từng phần trong mục xuất offline.") : ""}
      ${run.cvat_error ? notice(run.cvat_error, "error") : ""}
      ${run.cvat_status === "ready" && !url ? notice("URL task đã lưu không hợp lệ.", "warning") : ""}`;
   if (focused) $("#submit-cvat")?.focus({ preventScroll: true });
}

function renderCvatExport(run, parts, unavailable) {
   const key = JSON.stringify([run?.id, parts, Boolean(unavailable), runsLoaded]);
   if (cvatExportState === key) return;
   cvatExportState = key;
   const content = $("#cvat-export");
   if (!run) {
      content.innerHTML = notice(unavailable ? "Chọn một lượt có kết quả để xuất gói offline."
         : runsLoaded ? "Chưa có dữ liệu để xuất." : "Đang đọc lịch sử chạy…");
      return;
   }

   const base = runPath(run.id) + "/export?kind=";
   const part = parts > 1 ? "&part=1" : "";
   content.innerHTML = `
      ${parts > 1 ? `<label class="field">Phần ảnh và gói CVAT (1–${number(parts)})
         <input id="cvat-part" type="number" min="1" max="${parts}" value="1" required></label>` : ""}
      <div id="cvat-downloads" class="actions">
         ${download(base + "cvat" + part, "Gói YOLO cho CVAT")}
         ${download(base + "images" + part, "ZIP ảnh gốc")}
         ${download(base + "labels", "ZIP nhãn")}
      </div>
      <p class="muted" id="cvat-csv-note" role="status">Đang kiểm tra predictions.csv…</p>`;
   addPredictionsDownload(run.id);
}

async function addPredictionsDownload(runId) {
   const slot = $("#cvat-downloads");
   const note = $("#cvat-csv-note");
   try {
      const manifest = await api(runPath(runId) + "/images?limit=1");
      if (!slot.isConnected) return;
      if (manifest.confidence_file) {
         slot.insertAdjacentHTML("beforeend", download(runPath(runId) + "/export?kind=predictions", "predictions.csv"));
         note.hidden = true;
      } else {
         note.textContent = "Lượt chạy này chưa có predictions.csv.";
      }
   } catch (error) {
      if (!slot.isConnected) return;
      message("#cvat-csv-note", "Không kiểm tra được predictions.csv. " + error.message, "error");
   }
}

function safeCvatUrl(value) {
   if (!value) return null;
   try {
      const url = new URL(value);
      const local = ["localhost", "127.0.0.1", "[::1]"].includes(url.hostname);
      return !url.username &&
         !url.password &&
         !url.search &&
         !url.hash &&
         (url.protocol === "https:" || (local && url.protocol === "http:")) &&
         /^\/tasks\/[1-9]\d*(?:\/jobs\/[1-9]\d*)?$/.test(url.pathname)
         ? url.href
         : null;
   } catch {
      return null;
   }
}

async function loadGallery(id, offset = 0, fromEnd = false) {
   setPredictionRetry();
   const keepCurrent = galleryFor === id && !$("#gallery-content").hidden;
   const pageSize = keepCurrent
      ? galleryPageSize
      : settings?.processing.gallery_page_size;
   galleryFor = id;
   galleryLoading = true;
   const sequence = ++gallerySequence;
   $("#gallery").hidden = false;
   if (!keepCurrent) {
      ++imageSequence;
      $("#gallery-content").hidden = true;
      $("#detection-panel").hidden = true;
      $("#image-position").textContent = "";
      message("#gallery-error", "Đang đọc danh sách ảnh…");
   }
   try {
      const parameters = new URLSearchParams({ offset });
      if (pageSize) parameters.set("limit", pageSize);
      const result = await api(runPath(id) + "/images?" + parameters);
      if (sequence !== gallerySequence) return;
      if (!result.images.length) {
         message("#gallery-error", "Không có ảnh để hiển thị.");
         return;
      }
      gallery = result.images;
      galleryOffset = result.offset;
      galleryCount = result.count;
      galleryPageSize = result.page_size;
      $("#thumbnails").innerHTML = gallery
         .map(
            (item, index) =>
               '<button class="thumbnail" type="button" data-index="' +
               index +
               '" aria-label="' +
               esc("Xem ảnh " + item.name) +
               '"><img src="' +
               runPath(id) +
               "/images/" +
               item.id +
               '" alt="" loading="lazy"></button>',
         )
         .join("");
      $("#gallery-content").hidden = false;
      message("#gallery-error", "");
      showImage(fromEnd ? gallery.length - 1 : 0);
   } catch (error) {
      if (sequence === gallerySequence) {
         message("#gallery-error", error.message, "error");
         setPredictionRetry(() => loadGallery(id, offset, fromEnd));
      }
   } finally {
      if (sequence === gallerySequence) galleryLoading = false;
   }
}

function moveImage(step) {
   if (galleryLoading) return;
   const index = imageIndex + step;
   const position = galleryOffset + index;
   if (position < 0 || position >= galleryCount) return;
   if (index < 0)
      loadGallery(
         galleryFor,
         Math.max(0, galleryOffset - galleryPageSize),
         true,
      );
   else if (index >= gallery.length) loadGallery(galleryFor, position);
   else showImage(index);
}

function closePreviewFullscreen() {
   if (previewModal.open) previewModal.close();
   else if (document.fullscreenElement === preview)
      document.exitFullscreen().catch(() => {});
}

function updatePreviewExpand() {
   const expanded = document.fullscreenElement === preview || previewModal.open;
   const label = expanded ? "Thoát toàn màn hình" : "Xem ảnh toàn màn hình";
   previewExpand.setAttribute("aria-label", label);
   previewExpand.title = label;
   previewExpand.focus({ preventScroll: true });
}

async function togglePreviewFullscreen() {
   if (previewModal.open || document.fullscreenElement === preview) {
      closePreviewFullscreen();
      return;
   }
   if (document.fullscreenEnabled && preview.requestFullscreen) {
      try {
         await preview.requestFullscreen();
         return;
      } catch {
         // In embedded browsers fullscreen can be blocked by the host.
      }
   }
   if (!previewExpand.getClientRects().length) return;
   previewModal.append(preview);
   previewModal.showModal();
   updatePreviewExpand();
}

async function showImage(index) {
   const row = gallery[index];
   if (!row) return;
   setPredictionRetry();
   imageIndex = index;
   const sequence = ++imageSequence;
   const path = runPath(galleryFor) + "/images/" + row.id;
   imageResult = undefined;
   $("#image-position").textContent =
      number(galleryOffset + index + 1) + " / " + number(galleryCount);
   $("#previous-image").disabled = galleryOffset + index === 0;
   $("#next-image").disabled = galleryOffset + index + 1 === galleryCount;
   for (const thumbnail of $$(".thumbnail"))
      thumbnail.setAttribute(
         "aria-pressed",
         String(Number(thumbnail.dataset.index) === index),
      );
   const thumbnail = $('.thumbnail[aria-pressed="true"]');
   if (thumbnail) {
      const strip = $("#thumbnails");
      const selectedBox = thumbnail.getBoundingClientRect();
      const stripBox = strip.getBoundingClientRect();
      strip.scrollLeft +=
         Math.min(0, selectedBox.left - stripBox.left) +
         Math.max(0, selectedBox.right - stripBox.right);
   }
   $("#prediction-controls").hidden = true;
   $("#detection-panel").hidden = true;
   message("#image-message", "Đang đọc ảnh và prediction…");

   const frame = document.createElement("div");
   frame.className = "preview-frame";
   const img = new Image();
   img.alt = row.name;
   previewExpand.hidden = true;
   frame.append(img, previewExpand);
   preview.replaceChildren(frame);
   img.src = path;
   const [predictions, decoded] = await Promise.allSettled([
      api(path + "/predictions"),
      img.decode(),
   ]);
   if (sequence !== imageSequence) return;
   if (decoded.status === "rejected") {
      preview.replaceChildren();
      message(
         "#image-message",
         "Không mở được ảnh gốc trong snapshot.",
         "error",
      );
      setPredictionRetry(() => showImage(index));
      return;
   }
   if (predictions.status === "rejected") {
      message("#image-message", predictions.reason.message, "error");
      setPredictionRetry(() => showImage(index));
      return;
   }
   imageResult = predictions.value;
   if (
      img.naturalWidth !== imageResult.width ||
      img.naturalHeight !== imageResult.height
   ) {
      message(
         "#image-message",
         "Kích thước ảnh hiển thị không khớp vùng tọa độ dự đoán.",
         "error",
      );
      imageResult = undefined;
      setPredictionRetry(() => showImage(index));
      return;
   }
   const classNames = new Map(
      imageResult.detections.map((item) => [item.project_id, item.class_name]),
   );
   classFilter.replaceChildren(
      new Option("Tất cả", ""),
      ...[...classNames]
         .sort((a, b) => a[0] - b[0])
         .map(([id, name]) => new Option(name, id)),
   );
   $("#prediction-controls").hidden = !imageResult.detections.length;
   $("#detection-panel").hidden = false;
   message(
      "#image-message",
      imageResult.detections.length ? "" : "Không có prediction cho ảnh này.",
   );
   renderDetections();
   previewExpand.hidden = false;
}

function setPredictionRetry(retry) {
   retryPrediction = retry;
   $("#runs-retry-predictions").hidden = !retry;
}

function svgElement(kind, attributes) {
   const element = document.createElementNS(svgNamespace, kind);
   for (const [key, value] of Object.entries(attributes))
      element.setAttribute(key, value);
   return element;
}

function renderDetections() {
   if (!imageResult) return;
   const { width, height, detections } = imageResult;
   const matches =
      classFilter.value === ""
         ? detections
         : detections.filter(
              (item) => String(item.project_id) === classFilter.value,
           );
   const frame = $(".preview-frame", preview);
   $(":scope > svg", frame)?.remove();
   const overlay = svgElement("svg", {
      viewBox: "0 0 " + width + " " + height,
      "aria-hidden": "true",
   });
   const fontSize = Math.max(12, width / 66);
   for (const item of matches) {
      const [x1, y1, x2, y2] = item.bbox_xyxy;
      const color = colors[item.project_id % colors.length];
      if (bounds.checked)
         overlay.append(
            svgElement("rect", {
               x: x1,
               y: y1,
               width: x2 - x1,
               height: y2 - y1,
               fill: "none",
               stroke: color,
               "stroke-width": 1.7,
               "vector-effect": "non-scaling-stroke",
            }),
         );
      if (bounds.checked && labels.checked) {
         const caption = item.class_name + " " + percent(item.confidence);
         const captionWidth = Math.min(
            width,
            (caption.length * 0.62 + 0.65) * fontSize,
         );
         const left = Math.min(x1, width - captionWidth);
         const top = Math.max(0, y1 - fontSize * 1.25);
         overlay.append(
            svgElement("rect", {
               x: left,
               y: top,
               width: captionWidth,
               height: fontSize * 1.25,
               fill: "#0b1926",
               "fill-opacity": 0.94,
            }),
         );
         const text = svgElement("text", {
            x: left + fontSize * 0.3,
            y: top + fontSize,
            fill: color,
            "font-size": fontSize,
            "font-weight": 700,
         });
         text.textContent = caption;
         overlay.append(text);
      }
   }
   frame.append(overlay);
   labels.disabled = !bounds.checked;
   $("#detection-count").textContent =
      number(matches.length) + " / " + number(detections.length) + " bbox";
   $("#detections").innerHTML = matches.length
      ? table(
           [
              ["Class", (row) => row.class_name],
              ["Confidence", (row) => percent(row.confidence)],
              [
                 "BBox XYXY (px)",
                 (row) => row.bbox_xyxy.map(number).join(" / "),
              ],
           ],
           matches,
           { scrolling: true, label: "Prediction của ảnh" },
        )
      : notice("Không có detection để hiển thị.");
}

async function refreshRuns() {
   const sequence = ++runSequence;
   let result;
   try {
      result = await api("/api/runs");
   } catch (error) {
      if (sequence !== runSequence) return;
      const description = (runsLoaded
         ? "Không cập nhật được. Đang hiển thị dữ liệu lần tải gần nhất. "
         : "Không đọc được lịch sử chạy. ") + error.message;
      if (description !== historyError) {
         historyError = description;
         message("#runs-history-error", historyError, "error");
         if (!runsLoaded) renderList();
         if (page === "cvat") renderCvat();
      }
      throw error;
   }
   if (sequence !== runSequence) return;
   if (historyError) {
      historyError = "";
      message("#runs-history-error", "");
   }
   const changed =
      !runsLoaded || JSON.stringify(result) !== JSON.stringify(runs);
   runs = result;
   runsLoaded = true;
   if (!runs.some((run) => run.id === selected))
      setSelected(runs[0]?.id || null);
   if (!runs.some((run) => run.id === inferenceRunId))
      inferenceRunId = runs[0]?.id || null;
   if (changed) {
      renderRunsStats();
      renderList();
      overview();
      updateEvaluationRuns(runs);
   }
   if (page === "inference") renderRunResult();
   if (page === "runs") renderHistoryDetail();
   if (page === "cvat") renderCvat();
   message("#api-error", "");
}

async function poll() {
   try {
      if (!document.hidden || !runsLoaded) await refreshRuns();
   } catch (error) {
      message(
         "#api-error",
         "Không đọc được lịch sử chạy. " + error.message,
         "error",
      );
   } finally {
      window.setTimeout(poll, 2200);
   }
}

$("#open-run-dialog").addEventListener("click", () => runDialog.showModal());
$("#close-run-dialog").addEventListener("click", () => runDialog.close());

form.addEventListener("submit", async (event) => {
   event.preventDefault();
   if (!runDialog.open || submitting || start.disabled) return;
   const count = updateSelection();
   if (!count) return;
   const large = count >= settings.processing.large_run_confirmation;
   if (
      large &&
      !window.confirm(
         "Tạo nhãn cho " +
            number(count) +
            " ảnh? Lượt này có thể mất nhiều thời gian và dung lượng ổ đĩa.",
      )
   )
      return;
   submitting = true;
   start.disabled = true;
   message("#form-error", "");
   try {
      const run = await api("/api/runs", {
         name: form.elements.namedItem("name").value,
         source: source.value,
         image_limit: count,
         scope: form.elements.scope.value,
         confirm_large: large,
         send_to_cvat: !send.disabled && send.checked,
         sampling: $("#sampling").value,
         seed: $("#random-seed").disabled
            ? undefined
            : $("#random-seed").valueAsNumber,
         confidence_profile: $("#confidence-profile").value,
         confidence: $("#custom-confidence").disabled
            ? undefined
            : $("#custom-confidence").valueAsNumber,
         chunk_size: $("#chunk-size").valueAsNumber,
         batch_size: Number($("#batch-size").value),
         imgsz: Number($("#inference-imgsz").value),
         device: $("#inference-device").value,
      });
      inferenceRunId = run.id;
      sessionStorage.setItem("yolo.dashboard.inference-run", run.id);
      setSelected(run.id);
      send.checked = false;
      runDialog.close();
      await refreshRuns();
   } catch (error) {
      message(
         runDialog.open ? "#form-error" : "#api-error",
         error.message,
         "error",
      );
   } finally {
      submitting = false;
      updateSelection();
   }
});

runList.addEventListener("click", (event) => {
   const button = event.target.closest("[data-run]");
   if (!button) return;
   setSelected(button.dataset.run);
   for (const entry of $$("[data-run]", runList)) {
      const active = String(entry === button);
      entry.setAttribute("aria-pressed", active);
      entry.closest("tr").dataset.selected = active;
   }
   renderHistoryDetail();
   historyResult.scrollIntoView({ block: "start" });
   $("#runs-detail-title")?.focus({ preventScroll: true });
});

runsStatus.append(...Object.entries(pipelineLabels).map(([value, label]) => new Option(label, value)));
runsSearch.addEventListener("input", renderList);
runsStatus.addEventListener("change", renderList);
runsSort.addEventListener("change", renderList);
runsTabs.addEventListener("click", (event) => {
   const tab = event.target.closest('[role="tab"]');
   if (!tab) return;
   setHistoryTab(tab.getAttribute("aria-controls"));
   renderHistoryDetail();
});
runsTabs.addEventListener("keydown", (event) => {
   const index = runsTabButtons.indexOf(event.target);
   if (index === -1) return;
   const last = runsTabButtons.length - 1;
   const target = {
      ArrowRight: index === last ? 0 : index + 1,
      ArrowLeft: index === 0 ? last : index - 1,
      Home: 0,
      End: last,
   }[event.key];
   if (target === undefined) return;
   event.preventDefault();
   runsTabButtons[target].focus();
   runsTabButtons[target].click();
});
$("#runs-retry-predictions").addEventListener("click", () => retryPrediction?.());
$("#runs-refresh-log").addEventListener("click", () => {
   const run = runs.find((item) => item.id === selected);
   if (run) loadHistoryLog(run, true);
});

detail.addEventListener("click", (event) => {
   const link = event.target.closest("[data-export-run]");
   if (!link) return;
   setSelected(link.dataset.exportRun);
   renderList();
});

cvatRun.addEventListener("change", () => {
   if (cvatRouteRunId && cvatRun.value) {
      cvatRouteRunId = cvatRun.value;
      history.replaceState(history.state, "", "#cvat?run=" + encodeURIComponent(cvatRouteRunId));
   }
   setSelected(cvatRun.value);
   cvatSendError = undefined;
   renderList();
   renderCvat();
});

$("#cvat-actions").addEventListener("click", async (event) => {
   const button = event.target.closest("#submit-cvat");
   if (!button || button.disabled || sendingRunId || !cvatRun.value) return;
   const id = cvatRun.value;
   sendingRunId = id;
   cvatSendError = undefined;
   renderCvat();
   try {
      await api(runPath(id) + "/cvat", {});
      await refreshRuns().catch(() => {});
   } catch (error) {
      cvatSendError = { id, message: error.message };
   } finally {
      sendingRunId = undefined;
      if (page === "cvat") renderCvat();
   }
});

form.addEventListener("input", (event) =>
   updateSelection(event.target === source),
);
$("#cvat-export").addEventListener("input", (event) => {
   const input = event.target;
   if (input.id !== "cvat-part") return;
   for (const link of $$("#cvat-downloads a")) {
      const url = new URL(link.href || link.dataset.partUrl);
      if (!["images", "cvat"].includes(url.searchParams.get("kind"))) continue;
      if (input.validity.valid) {
         url.searchParams.set("part", input.value);
         link.href = url.href;
         link.removeAttribute("aria-disabled");
      } else {
         link.dataset.partUrl = url.href;
         link.removeAttribute("href");
         link.setAttribute("aria-disabled", "true");
      }
   }
});
$("#previous-image").addEventListener("click", () => moveImage(-1));
$("#next-image").addEventListener("click", () => moveImage(1));
$("#thumbnails").addEventListener("click", (event) => {
   const button = event.target.closest("[data-index]");
   if (button) showImage(Number(button.dataset.index));
});
for (const control of [bounds, labels, classFilter])
   control.addEventListener("change", renderDetections);
previewExpand.addEventListener("click", togglePreviewFullscreen);
preview.addEventListener("fullscreenchange", updatePreviewExpand);
previewModal.addEventListener("close", () => {
   previewModal.before(preview);
   updatePreviewExpand();
});
window.addEventListener("hashchange", changePage);

overview();
changePage();
api("/api/config")
   .then(renderConfig)
   .catch((error) => {
      message(
         "#form-error",
         "Không đọc được cấu hình. " + error.message,
         "error",
      );
      renderCvatConnection();
   });
poll();
