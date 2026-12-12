import {
   $,
   $$,
   api,
   cards,
   download,
   escapeHtml as esc,
   message,
   notice,
   number,
   percent,
   seconds,
   table,
} from "./dashboard-ui.js";
import { showReports } from "./dashboard-reports.js?v=report-history";
import { updateReviewRuns } from "./dashboard-cvat-review.js?v=cvat-evaluation";

const form = $("#run-form");
const runDialog = $("#run-dialog");
const source = $("#source");
const limit = $("#image-limit");
const send = $("#send");
const start = $("#start");
const runList = $("#run-list");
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
   importing: "Đang nhập nhãn",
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
let cvatState;
let submitting = false;
let sending = false;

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
   if (page === "inference" && previous !== page) {
      $("#inference-results").append(runPreview);
      $("#detection-panel").before(detail);
   } else if (page === "runs" && previous !== page) {
      $("#history-result").append(detail, runPreview);
   }
   if (page === "inference" || page === "runs") renderRunResult();
   if (
      previous &&
      (previous !== page || page === "evaluation") &&
      hash !== "main"
   ) {
      window.scrollTo(0, 0);
      heading.focus({ preventScroll: true });
   }
   if (page === "cvat") renderCvat();
   showReports(page, new URLSearchParams(query).get("run"));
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
   $("#connection").textContent = data.cvat_configured
      ? "Đã cấu hình API. Trạng thái gửi được ghi theo từng lần chạy."
      : "Chưa cấu hình token. Đặt CVAT_ACCESS_TOKEN và CVAT_SERVER_URL trong file .env ở thư mục dự án rồi khởi động lại dashboard.";
   overview();
   if (page === "cvat") renderCvat();
}

function setSelected(id) {
   selected = id;
   if (id) sessionStorage.setItem("yolo.dashboard.run", id);
   else sessionStorage.removeItem("yolo.dashboard.run");
}

function renderList() {
   const focusedId = document.activeElement?.dataset.run;
   $("#run-count").textContent = number(runs.length) + " lần chạy";
   runList.innerHTML = runs.length
      ? runs
           .map((run) => {
              const timestamp = new Date(run.created_at);
              return (
                 '<button class="run-entry" type="button" data-run="' +
                 esc(run.id) +
                 '" aria-pressed="' +
                 (run.id === selected) +
                 '"><strong>' +
                 esc(run.name) +
                 "</strong><small>" +
                 esc(pipelineLabels[run.status]) +
                 " · " +
                 (Number.isNaN(timestamp.valueOf())
                    ? "N/A"
                    : date.format(timestamp)) +
                 "</small></button>"
              );
           })
           .join("")
      : notice("Chưa có lần chạy nào.");
   if (focusedId)
      $$("[data-run]", runList)
         .find((button) => button.dataset.run === focusedId)
         ?.focus();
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

function renderRunResult() {
   const id = page === "inference" ? inferenceRunId : selected;
   const run = runs.find((item) => item.id === id);
   const state = JSON.stringify([runsLoaded, run, page]);
   if (state !== detailState) {
      detailState = state;
      if (!run) {
         detail.innerHTML = notice(
            !runsLoaded
               ? "Đang đọc kết quả…"
               : page === "inference"
                 ? "Chạy một lô ảnh để xem kết quả tại đây."
                 : "Kết quả của lượt chạy đã chọn sẽ hiện tại đây.",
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
   if (hasResults(run)) {
      if (galleryFor !== run.id) loadGallery(run.id);
   } else {
      galleryFor = undefined;
      galleryLoading = false;
      ++gallerySequence;
      ++imageSequence;
      $("#gallery").hidden = true;
      $("#detection-panel").hidden = true;
   }
}

function renderCvat() {
   const completed = runs.filter(hasResults);
   updateReviewRuns(completed, settings?.cvat_configured);
   const run = completed.find((item) => item.id === selected) || completed[0];
   const state = JSON.stringify([
      settings?.cvat_configured,
      settings?.processing.cvat_task_image_limit,
      completed.map((item) => [item.id, item.name]),
      run,
      runsLoaded,
   ]);
   if (state === cvatState) return;
   cvatState = state;
   const focused = document.activeElement?.id === "submit-cvat";
   cvatRun.replaceChildren(
      ...completed.map(
         (item) => new Option(item.name + " · " + item.id.slice(0, 8), item.id),
      ),
   );
   cvatRun.disabled = !run;
   if (run) cvatRun.value = run.id;
   const taskLimit = settings?.processing.cvat_task_image_limit;
   const parts =
      taskLimit && run
         ? Math.ceil(run.summary.images_processed / taskLimit)
         : 1;
   const part = parts > 1 ? "&part=1" : "";
   $("#cvat-export").innerHTML = run
      ? '<p class="muted">Nhãn YOLO 5 cột. Confidence được lưu trong predictions.csv.</p>' +
        (parts > 1
           ? '<label class="field">Chọn phần cần tải (1–' +
             number(parts) +
             ')<input id="cvat-part" type="number" min="1" max="' +
             parts +
             '" value="1" required></label>'
           : "") +
        '<div id="cvat-downloads" class="actions overview-actions">' +
        download(
           runPath(run.id) + "/export?kind=cvat" + part,
           "Gói YOLO cho CVAT",
        ) +
        download(
           runPath(run.id) + "/export?kind=images" + part,
           "ZIP ảnh gốc",
        ) +
        download(runPath(run.id) + "/export?kind=labels", "ZIP chỉ gồm nhãn") +
        "</div>"
      : notice(
           runsLoaded ? "Chưa có lần chạy hoàn tất." : "Đang đọc lịch sử chạy…",
        );
   if (run) addPredictionsDownload(run.id);
   const url = run?.cvat_status === "ready" ? safeCvatUrl(run.cvat_url) : null;
   const actionable =
      run && parts <= 1 && ["idle", "failed"].includes(run.cvat_status);
   const button = actionable
      ? '<button id="submit-cvat" class="button primary" type="button"' +
        (!settings?.cvat_configured || sending ? " disabled" : "") +
        ">" +
        (run.cvat_status === "failed" ? "Thử gửi lại" : "Gửi sang CVAT") +
        "</button>"
      : "";
   $("#cvat-actions").innerHTML = run
      ? '<div class="actions">' +
        status(run.cvat_status, cvatLabels) +
        (url
           ? '<a class="button primary" href="' +
             esc(url) +
             '" target="_blank" rel="noopener noreferrer">Mở trong CVAT ↗</a>'
           : button) +
        "</div>" +
        (parts > 1
           ? notice(
                "Một task CVAT nhận tối đa " +
                   number(taskLimit) +
                   " ảnh. Hãy tải từng phần trong mục xuất offline.",
             )
           : "") +
        (run.cvat_error ? notice(run.cvat_error, "error") : "") +
        (run.cvat_status === "ready" && !url
           ? notice("URL task đã lưu không hợp lệ.", "warning")
           : "")
      : "";
   if (focused) $("#submit-cvat")?.focus();
}

async function addPredictionsDownload(runId) {
   const slot = $("#cvat-downloads");
   try {
      const manifest = await api(runPath(runId) + "/images?limit=1");
      if (slot.isConnected && manifest.confidence_file) {
         slot.insertAdjacentHTML(
            "beforeend",
            download(
               runPath(runId) + "/export?kind=predictions",
               "Tải predictions.csv",
            ),
         );
      } else if (slot.isConnected) {
         slot.parentElement.insertAdjacentHTML(
            "beforeend",
            notice("Lần chạy này chưa có predictions.csv."),
         );
      }
   } catch (error) {
      if (slot.isConnected)
         slot.parentElement.insertAdjacentHTML(
            "beforeend",
            notice(error.message, "error"),
         );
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
      if (sequence === gallerySequence)
         message("#gallery-error", error.message, "error");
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
      return;
   }
   if (predictions.status === "rejected") {
      message("#image-message", predictions.reason.message, "error");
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
   const result = await api("/api/runs");
   if (sequence !== runSequence) return;
   const changed =
      !runsLoaded || JSON.stringify(result) !== JSON.stringify(runs);
   runs = result;
   runsLoaded = true;
   if (!runs.some((run) => run.id === selected))
      setSelected(runs[0]?.id || null);
   if (!runs.some((run) => run.id === inferenceRunId))
      inferenceRunId = runs[0]?.id || null;
   if (changed || !runList.childElementCount) {
      renderList();
      overview();
   }
   if (page === "inference" || page === "runs") renderRunResult();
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
   for (const entry of $$("[data-run]", runList))
      entry.setAttribute("aria-pressed", String(entry === button));
   renderRunResult();
});

detail.addEventListener("click", (event) => {
   const link = event.target.closest("[data-export-run]");
   if (!link) return;
   setSelected(link.dataset.exportRun);
   renderList();
});

cvatRun.addEventListener("change", () => {
   setSelected(cvatRun.value);
   message("#cvat-error", "");
   renderList();
   renderCvat();
});

$("#cvat-actions").addEventListener("click", async (event) => {
   const button = event.target.closest("#submit-cvat");
   if (!button || sending || !cvatRun.value) return;
   sending = true;
   button.disabled = true;
   const id = cvatRun.value;
   message("#cvat-error", "");
   try {
      await api(runPath(id) + "/cvat", {});
      await refreshRuns();
   } catch (error) {
      message("#cvat-error", error.message, "error");
   } finally {
      sending = false;
      cvatState = undefined;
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
      $("#connection").textContent = "Không đọc được cấu hình CVAT.";
   });
poll();
