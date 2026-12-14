import { $, $$, api, cards, escapeHtml as esc, hasNumber, notice, number, panel, percent, points, table } from './dashboard-ui.js';
import { attachGroundTruthChart } from './dashboard-ground-truth-chart.js';

const views = ['baseline', 'review', 'quality', 'visual'];
const runSelect = $('#evaluation-run');
const reviewContent = $('#review-evaluation-content');
const qualityContent = $('#evaluation-quality-content');
const runGroundTruth = $('#evaluation-run-gt-summary');
const visualRun = $('#evaluation-visual-run');
let galleryResizeObserver;
let groundTruthChartCleanup;
const importedDate = new Intl.DateTimeFormat('vi-VN', { dateStyle: 'short', timeStyle: 'short' });
const runPattern = /^[a-f0-9]{32}$/i;
let availableRuns = [];
let currentRun = null;
let currentView;
let review;
let reviewError;
let reviewLoading = false;
let reviewRequest = 0;
let qualityRequest = 0;

const runPath = runId => '/api/runs/' + encodeURIComponent(runId);
const cvatLink = runId => runId && runPattern.test(runId) ? '#cvat?run=' + encodeURIComponent(runId) : '#cvat';

function evaluationLink(view, runId, image, compareGroundTruth = false) {
  const query = new URLSearchParams();
  if (runId) query.set('run', runId);
  if (view !== (runId ? 'review' : 'baseline')) query.set('view', view);
  if (image != null) query.set('image', image);
  if (compareGroundTruth) query.set('gt', '1');
  return '#evaluation' + (query.size ? '?' + query : '');
}

runSelect.addEventListener('change', () => {
  location.hash = evaluationLink(currentView, runSelect.value);
});

function renderRunOptions() {
  const options = availableRuns.map(run => new Option(run.name + ' · ' + run.id.slice(0, 8), run.id));
  if (currentRun && !availableRuns.some(run => run.id === currentRun)) {
    options.unshift(new Option(currentRun, currentRun));
  }
  runSelect.replaceChildren(new Option('Chọn lượt chạy có kết quả', ''), ...options);
  runSelect.value = currentRun ?? '';
  runSelect.disabled = !options.length;
}

export function updateEvaluationRuns(runs) {
  const next = runs.filter(run => ['done', 'partial'].includes(run.status) && run.summary);
  const changed = JSON.stringify(next.map(run => [run.id, run.name, run.source_label])) !==
    JSON.stringify(availableRuns.map(run => [run.id, run.name, run.source_label]));
  availableRuns = next;
  if (changed && currentView) {
    renderRunOptions();
    if (currentView === 'review' && review) renderReview();
  }
}

function resetReview() {
  ++reviewRequest;
  review = undefined;
  reviewError = undefined;
  reviewLoading = false;
}

export function leaveEvaluation() {
  if (!currentView) return;
  currentView = undefined;
  currentRun = null;
  resetReview();
  ++qualityRequest;
  groundTruthChartCleanup?.();
  runGroundTruth.replaceChildren();
  delete runGroundTruth.dataset.run;
  closeVisualZoom();
  galleryResizeObserver?.disconnect();
  visualRun.replaceChildren();
  delete visualRun.dataset.run;
}

export function showEvaluation(runId, view, image, compareGroundTruth = false) {
  const nextView = views.includes(view) ? view : runId ? 'review' : 'baseline';
  const galleryKey = JSON.stringify([runId, image, compareGroundTruth]);
  if (nextView !== 'visual' || visualRun.dataset.run !== galleryKey) closeVisualZoom();
  if (currentRun !== runId || nextView !== 'quality') ++qualityRequest;
  if (currentRun !== runId) resetReview();
  currentRun = runId;
  currentView = nextView;
  for (const link of $$('#evaluation-nav a')) {
    const name = link.dataset.evaluationView;
    link.href = evaluationLink(name, runId);
    if (name === nextView) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  for (const section of $$('[data-evaluation-panel]')) section.hidden = section.dataset.evaluationPanel !== nextView;
  $('#evaluation-run-context').hidden = nextView === 'baseline';
  $('#evaluation-cvat-link').href = cvatLink(runId);
  renderRunOptions();

  if (nextView === 'review') {
    renderReview();
    showRunGroundTruth(runId);
    if (runPattern.test(runId ?? '') && !review && !reviewError && !reviewLoading) loadReview(runId);
  }
  if (nextView === 'quality') loadQuality(runId);
  if (nextView === 'visual') {
    visualRun.hidden = !runId;
    $('#evaluation-visual-reference').hidden = Boolean(runId);
    if (runId && visualRun.dataset.run !== galleryKey) {
      galleryResizeObserver?.disconnect();
      visualRun.dataset.run = galleryKey;
      if (runPattern.test(runId)) renderRunGallery(runId, image, compareGroundTruth);
      else visualRun.innerHTML = notice('Mã lượt chạy không hợp lệ.', 'error');
    }
  }
  return nextView;
}

async function loadReview(runId) {
  const request = ++reviewRequest;
  reviewError = undefined;
  reviewLoading = true;
  if (currentView === 'review') renderReview();
  try {
    const result = await api(runPath(runId) + '/review');
    if (request !== reviewRequest) return;
    review = result;
  } catch (error) {
    if (request !== reviewRequest) return;
    reviewError = error.message;
  }
  reviewLoading = false;
  if (currentView === 'review') renderReview();
}

function showReviewState(target) {
  if (!currentRun) target.innerHTML = panel('Chọn lượt chạy', notice('Chọn lượt chạy có kết quả để đọc thông tin annotation.'));
  else if (!runPattern.test(currentRun)) target.innerHTML = notice('Mã lượt chạy không hợp lệ.', 'error');
  else if (reviewError) {
    target.innerHTML = notice(reviewError, 'error') + '<div><button class="button" type="button">Thử tải lại</button></div>';
    $('button', target).addEventListener('click', () => loadReview(currentRun));
  } else if (!review) target.innerHTML = notice('Đang đọc thông tin annotation…');
  else return true;
  return false;
}

const boxShare = totalKey => (count, scores) => {
  const total = scores[totalKey];
  return hasNumber(count) && hasNumber(total) && total > 0
    ? number(count) + ' (' + percent(count / total) + ')' : number(count);
};
const shareOfPrelabels = boxShare('initial_boxes');
const reviewMetrics = [
  ['BBox pre-label', 'initial_boxes', 'Tổng số dự đoán YOLO trước khi annotator chỉnh sửa.'],
  ['BBox sau hiệu chỉnh', 'final_boxes', 'Tổng số BBox trong bản nhãn đã nhập từ CVAT.'],
  ['Giữ nguyên', 'unchanged', 'Hộp ghép cùng lớp và trong dung sai theo từng cạnh.', shareOfPrelabels],
  ['Chỉnh vị trí hoặc kích thước', 'adjusted', 'Hộp ghép vẫn cùng lớp, tọa độ thay đổi ngoài dung sai.'],
  ['Đổi lớp', 'relabelled', 'Hộp ghép đổi lớp, tọa độ vẫn trong dung sai.'],
  ['Chỉnh BBox và đổi lớp', 'adjusted_and_relabelled', 'Hộp ghép đổi cả tọa độ và lớp.'],
  ['Xóa', 'deleted', 'Hộp pre-label không ghép được với hộp sau hiệu chỉnh.', shareOfPrelabels],
  ['Thêm', 'added', 'Hộp sau hiệu chỉnh không ghép với hộp pre-label.', boxShare('final_boxes')],
  ['Correction Rate', 'correction_rate_pct', '(BBox pre-label − BBox giữ nguyên) / BBox pre-label. BBox thêm mới nằm ngoài công thức.', points],
];

function showRunGroundTruth(runId) {
  runGroundTruth.hidden = !runPattern.test(runId ?? '');
  if (runGroundTruth.hidden || runGroundTruth.dataset.run === runId) return;
  groundTruthChartCleanup?.();
  runGroundTruth.dataset.run = runId;
  runGroundTruth.innerHTML = '<details><summary>Đối chiếu ground truth toàn Run</summary>' +
    '<div class="evaluation-gt-result" aria-live="polite"></div></details>';
  const details = $('details', runGroundTruth);
  const target = $('.evaluation-gt-result', details);
  let loaded = false;

  async function load() {
    loaded = true;
    target.innerHTML = notice('Đang xác minh và đối chiếu ảnh trong lượt chạy…');
    try {
      const report = await api(runPath(runId) + '/review/ground-truth-comparison');
      if (!target.isConnected) return;
      if (!report.available) target.innerHTML = notice(report.reason);
      else renderRunGroundTruth(target, runId, report);
    } catch (error) {
      if (!target.isConnected) return;
      target.innerHTML = notice(error.message, 'error') + '<div><button class="button" type="button">Thử tải lại</button></div>';
      $('button', target).addEventListener('click', load);
    }
  }

  details.addEventListener('toggle', () => {
    if (details.open && !loaded) load();
  });
}

function csvField(value) {
  if (typeof value === 'number') return String(value);
  const text = String(value ?? '');
  const safe = /^(?:[\t\r\n]|\s*[=+\-@])/.test(text) ? "'" + text : text;
  return '"' + safe.replaceAll('"', '""') + '"';
}

const groundTruthMetricLabels = ['Precision', 'Recall', 'F1'];

function groundTruthMetrics(summary) {
  const { matched: tp, fp, fn } = summary ?? {};
  if (![tp, fp, fn].every(hasNumber)) return [null, null, null];
  const ratio = (numerator, denominator) => denominator ? numerator / denominator : null;
  return [ratio(tp, tp + fp), ratio(tp, tp + fn), ratio(2 * tp, 2 * tp + fp + fn)];
}

function groundTruthComparisonMetrics(before, after) {
  const beforeMetrics = groundTruthMetrics(before);
  const afterMetrics = groundTruthMetrics(after);
  return groundTruthMetricLabels.map((label, index) => {
    const initial = beforeMetrics[index];
    const final = afterMetrics[index];
    return { label, before: initial, after: final,
      difference: initial == null || final == null ? null : final - initial };
  });
}

const metricDelta = new Intl.NumberFormat('vi-VN', { maximumFractionDigits: 2, signDisplay: 'exceptZero' });

function renderPairedGroundTruth(paired, rows) {
  if (!paired?.images_compared) return notice('Chưa có ảnh đủ ground truth, pre-label và nhãn sau hiệu chỉnh để so sánh trước/sau.');
  return '<section class="evaluation-gt-paired"><div class="section-header"><h3>So sánh trước và sau hiệu chỉnh</h3>' +
    '<button type="button" class="button" data-gt-png-download>Tải PNG</button></div>' +
    '<p class="report-context">Cùng ' + number(paired.images_compared) + ' ảnh, cùng ground truth và ngưỡng IoU. ' +
    'Chênh lệch là sau trừ trước, tính bằng điểm phần trăm trước khi làm tròn. Chỉ số được tính từ tổng TP, FP và FN của từng phiên bản.</p>' +
    '<figure class="evaluation-gt-chart"><div><canvas role="img" aria-label="Biểu đồ cột Precision, Recall và F1 trước và sau hiệu chỉnh. Số liệu đầy đủ trong bảng bên dưới."></canvas></div>' +
    '<div data-gt-png-message role="status"></div></figure>' +
    table([['Chỉ số', row => row.label], ['Pre-label', row => percent(row.before)],
      ['Sau hiệu chỉnh', row => percent(row.after)],
      ['Chênh lệch', row => row.difference == null ? '—' : metricDelta.format(row.difference * 100) + ' đpt']],
    rows, { label: 'So sánh Precision, Recall và F1 trước và sau hiệu chỉnh' }) + '</section>';
}

function downloadRunGroundTruthCsv(runId, report, categories) {
  const bboxColumns = [['ground_truth_count', 'BBox ground truth'], ['corrected_count', 'BBox sau hiệu chỉnh'],
    ...categories.map(([key, label]) => [key, 'BBox ' + label.toLocaleLowerCase('vi')])];
  const bboxCounts = summary => bboxColumns.map(([key]) => summary?.[key]);
  const asPercentage = value => value == null ? null : Number((value * 100).toFixed(2));
  const metricValues = summary => groundTruthMetrics(summary).map(asPercentage);
  const pairedColumns = groundTruthMetricLabels.flatMap(label => [label + ' trước (%)',
    label + ' sau trên cùng tập (%)', 'Chênh lệch ' + label + ' (điểm phần trăm)']);
  const pairedValues = (before, after) => groundTruthComparisonMetrics(before, after).flatMap(row =>
    [row.before, row.after, row.difference].map(asPercentage));
  const paired = report.paired;
  const rows = [
    ['Run ID', 'Phạm vi', 'Ảnh', 'Số ảnh', 'Ảnh đối chiếu được', ...bboxColumns.map(([, label]) => label),
      ...groundTruthMetricLabels.map(label => label + ' sau (%)'), 'Số ảnh có đủ hai phiên bản', ...pairedColumns, 'Ghi chú'],
    [runId, 'Tổng toàn Run', '', report.images_total, report.images_compared, ...bboxCounts(report.summary),
      ...metricValues(report.summary), paired?.images_compared ?? 0, ...pairedValues(paired?.before, paired?.after),
      'Các cột so sánh trước/sau dùng cùng tập ảnh có đủ hai phiên bản.'],
    ...report.images.map(row => [runId, 'Theo ảnh', row.name, 1, row.summary ? 1 : 0,
      ...bboxCounts(row.summary), ...metricValues(row.summary), row.before_summary ? 1 : 0,
      ...pairedValues(row.before_summary, row.before_summary ? row.summary : null),
      row.reason ?? row.before_reason ?? 'Đã đối chiếu']),
  ];
  const csv = rows.map(row => row.map(csvField).join(',')).join('\r\n') + '\r\n';
  const url = URL.createObjectURL(new Blob(['\ufeff', csv], { type: 'text/csv;charset=utf-8' }));
  const link = document.createElement('a');
  link.href = url;
  link.download = 'ground-truth-' + runId + '.csv';
  document.body.append(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function renderRunGroundTruth(target, runId, report) {
  const categories = [['missing_object', 'Bỏ sót'], ['classification_error', 'Sai lớp'], ['localization_error', 'Lệch vị trí']];
  const totals = report.summary;
  const runMetrics = groundTruthMetrics(totals);
  const paired = report.paired;
  const pairedRows = groundTruthComparisonMetrics(paired?.before, paired?.after).map(row => ({ ...row,
    differenceLabel: row.difference == null ? '—' : metricDelta.format(row.difference * 100) + ' đpt',
  }));
  target.innerHTML = '<p class="report-context">' +
    esc(report.source + ' · ' + report.split + ' · IoU ghép ≥ ' + number(report.match_iou)) + '</p>' +
    '<div class="section-header"><strong>' + number(report.images_compared) + ' / ' + number(report.images_total) +
    ' ảnh đối chiếu được</strong><button class="button" type="button" data-gt-run-download>Tải CSV</button></div>' +
    renderPairedGroundTruth(paired, pairedRows) +
    (totals ? '<dl class="evaluation-facts evaluation-gt-totals">' + groundTruthMetricLabels.map((label, index) =>
      '<div><dt>' + label + '</dt><dd data-gt-run-metric="' + label.toLowerCase() + '">' + percent(runMetrics[index]) + '</dd></div>',
    ).join('') + '</dl><p class="report-context">Chỉ số toàn Run tính từ tổng TP, FP và FN của các ảnh đã đối chiếu.</p>' +
    '<dl class="evaluation-facts evaluation-gt-totals">' + categories.map(([key, label]) =>
      '<div><dt>' + label + '</dt><dd data-gt-run-total="' + key + '">' + number(totals[key]) + '</dd></div>',
    ).join('') + '</dl>' : notice('Chưa có ảnh đủ dữ liệu để đối chiếu.')) +
    '<div class="evaluation-gallery-toolbar"><label class="field">Tìm tên ảnh <input type="search" data-gt-run-search></label>' +
    '<label class="field">Hiển thị <select data-gt-run-filter><option value="">Tất cả ảnh</option>' +
    '<option value="differences">Có sai khác</option><option value="unavailable">Chưa đối chiếu</option></select></label></div>' +
    '<div data-gt-run-rows></div>';

  const search = $('[data-gt-run-search]', target);
  $('[data-gt-run-download]', target).addEventListener('click', () => downloadRunGroundTruthCsv(runId, report, categories));
  const chart = $('.evaluation-gt-chart', target);
  if (chart) groundTruthChartCleanup = attachGroundTruthChart(chart, $('[data-gt-png-download]', target), pairedRows, report, runId);
  const filter = $('[data-gt-run-filter]', target);
  const rows = $('[data-gt-run-rows]', target);
  const limit = 25;
  let offset = 0;

  function renderRows() {
    const query = search.value.trim().toLocaleLowerCase('vi');
    const matches = report.images.filter(row => row.name.toLocaleLowerCase('vi').includes(query) &&
      (!filter.value || (filter.value === 'unavailable' ? !row.summary :
        row.summary && categories.some(([key]) => row.summary[key] > 0))));
    if (!matches.length) {
      rows.innerHTML = notice('Không có ảnh khớp bộ lọc.');
      return;
    }
    rows.innerHTML = '<div class="table-wrap" tabindex="0" role="region" aria-label="Đối chiếu ground truth theo ảnh"><table>' +
      '<thead><tr><th scope="col">Ảnh</th>' + categories.map(([, label]) => '<th scope="col">' + label + '</th>').join('') +
      groundTruthMetricLabels.map(label => '<th scope="col">' + label + '</th>').join('') +
      '<th scope="col">Ghi chú</th></tr></thead><tbody>' + matches.slice(offset, offset + limit).map(row =>
        '<tr><th scope="row"><a href="' + esc(evaluationLink('visual', runId, row.image_id, true)) + '">' + esc(row.name) + '</a></th>' +
        categories.map(([key]) => '<td>' + (row.summary ? number(row.summary[key]) : '—') + '</td>').join('') +
        groundTruthMetrics(row.summary).map(value => '<td>' + (value == null ? '—' : percent(value)) + '</td>').join('') +
        '<td>' + esc(row.reason ?? 'Đã đối chiếu') + '</td></tr>',
      ).join('') + '</tbody></table></div>' +
      (matches.length > limit ? '<div class="section-header quality-pagination"><span class="muted">' +
        number(offset + 1) + '–' + number(Math.min(offset + limit, matches.length)) + ' / ' + number(matches.length) + ' ảnh</span>' +
        '<div class="actions"><button type="button" class="button" data-gt-run-page="-1"' + (!offset ? ' disabled' : '') + '>Trang trước</button>' +
        '<button type="button" class="button" data-gt-run-page="1"' + (offset + limit >= matches.length ? ' disabled' : '') +
        '>Trang sau</button></div></div>' : '');
    for (const button of $$('[data-gt-run-page]', rows)) {
      button.addEventListener('click', () => {
        offset += Number(button.dataset.gtRunPage) * limit;
        renderRows();
        ($('[data-gt-run-page="' + button.dataset.gtRunPage + '"]:not(:disabled)', rows) ??
          $('[data-gt-run-page]:not(:disabled)', rows))?.focus();
      });
    }
  }

  function filterRows() {
    offset = 0;
    renderRows();
  }
  rows.addEventListener('click', event => {
    if (event.target.closest('a') || window.getSelection()?.toString()) return;
    const link = event.target.closest('tbody tr')?.querySelector('a');
    if (link) link.click();
  });
  search.addEventListener('input', filterRows);
  filter.addEventListener('change', filterRows);
  renderRows();
}

function renderReview() {
  if (!showReviewState(reviewContent)) return;
  const run = availableRuns.find(run => run.id === currentRun);
  const annotation = review.annotation;
  const scores = annotation?.evaluation;
  const imported = new Date(annotation?.imported_at);
  const task = annotation?.task_id ?? review.task_id;
  const facts = [
    ['Run ID', currentRun], ['Dataset / nguồn', run?.source_label ?? 'N/A'],
    ['CVAT Task ID', task == null ? 'N/A' : '#' + task],
    ['Số ảnh', number(review.image_count)],
    ['Thời điểm nhập', annotation?.imported_at && Number.isFinite(imported.valueOf()) ? importedDate.format(imported) : 'N/A'],
  ];
  reviewContent.innerHTML = panel('Thông tin lượt chạy', '<dl class="evaluation-facts">' + facts.map(([label, value]) =>
    '<div><dt>' + esc(label) + '</dt><dd>' + esc(value) + '</dd></div>',
  ).join('') + '</dl>') + (scores ? cards([
    ['BBox pre-label', number(scores.initial_boxes), 'Nhãn YOLO gốc'],
    ['BBox sau hiệu chỉnh', number(scores.final_boxes), 'Nhãn đã nhập từ CVAT'],
    ['Correction Rate', points(scores.correction_rate_pct), 'Tỷ lệ pre-label cần can thiệp'],
  ]) + panel('Thay đổi annotation',
    table([['Chỉ số', metric => metric[0]], ['Kết quả', ([, key, , format = number]) => format(scores[key], scores)],
      ['Cách đọc', metric => metric[2]]], reviewMetrics, { label: 'Kết quả đối chiếu nhãn' }) +
    '<p class="report-context">Tỷ lệ giữ nguyên và xóa tính trên BBox pre-label. Tỷ lệ thêm tính trên BBox sau hiệu chỉnh.</p>' +
    '<p class="report-context">Ngưỡng ghép IoU ' + esc(number(scores.match_iou)) +
    ' · Dung sai ' + esc(number(scores.tolerance_px)) + ' px mỗi cạnh</p>')
    : panel('Kết quả đối chiếu', notice(annotation
      ? 'Đã nhập ' + number(annotation.bbox_count) + ' BBox. Dùng chức năng Đánh giá trong Tích hợp CVAT để tạo kết quả đối chiếu.'
      : 'Lượt chạy này chưa có nhãn đã hiệu chỉnh. Hãy nhập annotation trong Tích hợp CVAT.') +
      '<div class="actions"><a class="button" href="' + esc(cvatLink(currentRun)) + '">Mở Tích hợp CVAT</a></div>'));
}

function qualityBadge(status) {
  const tones = { PASS: 'done', WARNING: 'partial', FAIL: 'failed' };
  return '<span class="pill ' + tones[status] + '">' + esc(status) + '</span>';
}

function qualityFindings(findings) {
  return '<ul class="quality-findings">' + findings.map(finding => '<li><strong>' +
    (finding.severity === 'error' ? 'Lỗi' : 'Cảnh báo') + '</strong> · ' +
    (finding.box != null ? 'BBox #' + number(finding.box) + ' · ' : '') + esc(finding.message) + '</li>').join('') + '</ul>';
}

async function loadQuality(runId) {
  const request = ++qualityRequest;
  if (!runId) {
    qualityContent.innerHTML = panel('Chọn lượt chạy', notice('Chọn Run đã nhập nhãn từ CVAT để chạy Quality Check.'));
    return;
  }
  if (!runPattern.test(runId)) {
    qualityContent.innerHTML = notice('Mã lượt chạy không hợp lệ.', 'error');
    return;
  }
  qualityContent.innerHTML = notice('Đang kiểm tra annotation và đối chiếu snapshot…');
  try {
    const report = await api(runPath(runId) + '/review/quality');
    if (request === qualityRequest) renderQuality(report, runId);
  } catch (error) {
    if (request !== qualityRequest) return;
    qualityContent.innerHTML = notice(error.message, 'error') +
      '<div class="actions"><button class="button" type="button" data-quality-run>Thử kiểm tra lại</button>' +
      '<a class="button" href="' + esc(cvatLink(runId)) + '">Mở Tích hợp CVAT</a></div>';
    $('[data-quality-run]', qualityContent).addEventListener('click', () => loadQuality(runId));
  }
}

function renderQuality(report, runId) {
  const summary = report.summary;
  const labels = {
    unexpected_image: 'Ảnh ngoài snapshot', missing_image: 'Thiếu ảnh snapshot', unreadable_image: 'Ảnh không đọc được',
    missing_annotation: 'Thiếu annotation của ảnh', image_record_format: 'Sai định dạng bản ghi ảnh',
    invalid_image_size: 'Kích thước ảnh không hợp lệ', image_size_mismatch: 'Kích thước ảnh không khớp',
    invalid_box_list: 'Sai định dạng danh sách BBox', box_limit: 'Vượt giới hạn BBox',
    box_format: 'Sai định dạng BBox', unknown_class: 'Lớp ngoài taxonomy', invalid_coordinates: 'Tọa độ không hợp lệ',
    invalid_box_size: 'BBox có kích thước không dương', box_outside_image: 'BBox nằm ngoài ảnh',
    exact_duplicate: 'BBox trùng chính xác',
  };
  qualityContent.innerHTML = panel('Kết quả kiểm tra cấu trúc',
    '<div class="section-header quality-toolbar"><div class="actions">' + qualityBadge(report.status) +
    '<span class="muted">Kiểm tra lúc ' + esc(importedDate.format(new Date(report.checked_at))) + '</span></div>' +
    '<button class="button" type="button" data-quality-run>Kiểm tra lại</button></div>' +
    '<p class="report-context">PASS: không có vấn đề theo các quy tắc đang chạy. WARNING: có cảnh báo và không có lỗi. FAIL: có ít nhất một lỗi.</p>' +
    '<p class="report-context">Cảnh báo trùng lặp chỉ áp dụng khi lớp và cả bốn tọa độ giống hệt. Kết quả phản ánh cấu trúc, không đánh giá độ chính xác của nhãn.</p>' +
    (report.run_issues.length ? '<h3>Vấn đề cấp lượt chạy</h3>' + qualityFindings(report.run_issues) : '')) +
    cards([
      ['Ảnh đã kiểm tra', number(summary.images_checked), number(summary.bbox_checked) + ' BBox đã kiểm tra'],
      ['Kết quả theo ảnh', number(summary.images_passed) + ' PASS',
        number(summary.images_with_warnings) + ' WARNING · ' + number(summary.images_failed) + ' FAIL'],
      ['Vấn đề phát hiện', number(summary.error_count) + ' lỗi', number(summary.warning_count) + ' cảnh báo'],
    ]) + panel('Kết quả theo ảnh', report.images.length ?
      '<div class="quality-filters"><label class="field">Tên ảnh <input type="search" data-quality-search></label>' +
      '<label class="field">Trạng thái <select data-quality-status><option value="">Tất cả</option>' +
      '<option value="PASS">PASS</option><option value="WARNING">WARNING</option><option value="FAIL">FAIL</option></select></label>' +
      '<label class="field">Loại vấn đề <select data-quality-type><option value="">Tất cả</option></select></label></div>' +
      '<div data-quality-rows></div>' : notice('Không có bản ghi theo ảnh để hiển thị.'));
  $('[data-quality-run]', qualityContent).addEventListener('click', () => loadQuality(runId));
  if (!report.images.length) return;

  const search = $('[data-quality-search]', qualityContent);
  const status = $('[data-quality-status]', qualityContent);
  const type = $('[data-quality-type]', qualityContent);
  const rows = $('[data-quality-rows]', qualityContent);
  const types = new Set(report.images.flatMap(image => image.issues.map(finding => finding.code)));
  type.append(...Object.entries(labels).filter(([code]) => types.has(code)).map(([code, label]) => new Option(label, code)));
  const priority = { FAIL: 0, WARNING: 1, PASS: 2 };
  const images = [...report.images].sort((a, b) => priority[a.status] - priority[b.status]);
  const size = 12;
  let offset = 0;

  function renderRows() {
    const query = search.value.trim().toLocaleLowerCase('vi');
    const matches = images.filter(image => image.name.toLocaleLowerCase('vi').includes(query) &&
      (!status.value || image.status === status.value) &&
      (!type.value || image.issues.some(finding => finding.code === type.value)));
    if (!matches.length) {
      rows.innerHTML = notice('Không có ảnh khớp bộ lọc.');
      return;
    }
    rows.innerHTML = '<div class="quality-image-rows">' + matches.slice(offset, offset + size).map(image => {
      const link = image.image_id == null ? '' : '<a class="button" href="' +
        esc(evaluationLink('visual', runId, image.image_id)) + '">Mở trong Visual QA</a>';
      return '<article class="quality-image-row"><div class="section-header"><h3>' + esc(image.name) +
        '</h3>' + qualityBadge(image.status) + '</div><div class="section-header"><p class="muted">' +
        number(image.bbox_checked) + ' BBox đã kiểm tra</p>' + link + '</div>' +
        (image.issues.length ? qualityFindings(image.issues) : '') + '</article>';
    }).join('') + '</div>' +
      '<div class="section-header quality-pagination"><span class="muted">' + number(offset + 1) + '–' +
      number(Math.min(offset + size, matches.length)) + ' / ' + number(matches.length) + ' ảnh</span>' +
      '<div class="actions"><button class="button" type="button" data-quality-page="-1"' +
      (offset === 0 ? ' disabled' : '') + '>Trang trước</button><button class="button" type="button" data-quality-page="1"' +
      (offset + size >= matches.length ? ' disabled' : '') + '>Trang sau</button></div></div>';
    for (const button of $$('[data-quality-page]', rows)) {
      button.addEventListener('click', () => {
        const step = Number(button.dataset.qualityPage);
        offset += step * size;
        renderRows();
        ($('[data-quality-page="' + step + '"]:not(:disabled)', rows) ??
          $('[data-quality-page]:not(:disabled)', rows))?.focus();
      });
    }
  }

  function applyFilters() {
    offset = 0;
    renderRows();
  }
  search.addEventListener('input', applyFilters);
  status.addEventListener('change', applyFilters);
  type.addEventListener('change', applyFilters);
  renderRows();
}

const boxColors = ['#63e3a6', '#f3ca70', '#65cef3', '#f893cd', '#9e9bff', '#f39b72', '#d0e184', '#9bc3ff'];

function drawImageBoxes(overlay, detections, width, selectedClass, visible) {
  overlay.replaceChildren();
  if (!visible) return;
  const fontSize = Math.max(12, width / 75);
  for (const box of detections) {
    if (selectedClass && selectedClass !== String(box.project_id)) continue;
    const [x1, y1, x2, y2] = box.bbox_xyxy;
    const rect = document.createElementNS(overlay.namespaceURI, 'rect');
    const label = document.createElementNS(overlay.namespaceURI, 'text');
    const color = boxColors[box.project_id % boxColors.length];
    for (const [key, value] of Object.entries({ x: x1, y: y1, width: x2 - x1, height: y2 - y1, stroke: color })) rect.setAttribute(key, value);
    for (const [key, value] of Object.entries({ x: x1 + 2, y: Math.max(fontSize, y1 - 3), fill: color, 'font-size': fontSize })) label.setAttribute(key, value);
    label.textContent = box.class_name;
    overlay.append(rect, label);
  }
}

const approvalActions = {
  approved: ['Phê duyệt', 'Đã phê duyệt', 'done'],
  needs_revision: ['Yêu cầu chỉnh sửa', 'Cần chỉnh sửa', 'partial'],
  rejected: ['Từ chối', 'Đã từ chối', 'failed'],
};
const approvalLabels = { pending: 'Chờ duyệt', ...Object.fromEntries(Object.entries(approvalActions).map(([key, [, label]]) => [key, label])) };

async function showImageApproval(slot, url, runId, onSaved, feedback = '', draft) {
  slot.innerHTML = '<h3>Kiểm duyệt ảnh</h3>' + notice('Đang đọc quyết định và kết quả kiểm tra…');
  let state;
  try {
    state = await api(url + '/approval');
  } catch (error) {
    if (!slot.isConnected) return;
    slot.innerHTML = '<h3>Kiểm duyệt ảnh</h3>' + notice(error.message, 'warning') +
      '<div class="actions"><button class="button" type="button">Thử tải lại</button></div>';
    $('button', slot).addEventListener('click', () => showImageApproval(slot, url, runId, onSaved, '', draft));
    return;
  }
  if (slot.isConnected) renderImageApproval(slot, url, runId, onSaved, state, feedback, draft);
}

function renderImageApproval(slot, url, runId, onSaved, state, feedback = '', draft, tone = 'error') {
  const { decision } = state;
  const action = approvalActions[decision?.status];
  const isCurrent = Boolean(decision?.is_current);
  const status = isCurrent ? action[1] : decision ? 'Chờ kiểm duyệt lại' : 'Chờ kiểm duyệt';
  const statusTone = isCurrent ? action[2] : decision ? 'partial' : '';
  const findings = state.issues.length
    ? '<details><summary>Vấn đề cấu trúc của ảnh (' + number(state.issues.length) + ')</summary>' +
      qualityFindings(state.issues) + '</details>'
    : '';
  const reason = !state.can_approve
    ? notice('Ảnh còn lỗi FAIL. Có thể yêu cầu chỉnh sửa hoặc từ chối.', 'warning') : '';
  const previous = decision ? '<div class="approval-saved"><p class="muted">' +
    (isCurrent ? 'Lưu lúc ' : 'Quyết định trước: ' + esc(action[1]) + ' · ') +
    esc(importedDate.format(new Date(decision.decided_at))) + '</p>' +
    (decision.note ? '<p class="approval-note">' + esc(decision.note) + '</p>' : '') + '</div>' : '';
  slot.innerHTML = '<div class="section-header"><h3>Kiểm duyệt ảnh</h3><span class="pill ' + statusTone +
    '" data-approval-status>' + esc(status) + '</span></div>' +
    '<div class="actions"><span class="muted">Quality Check</span>' + qualityBadge(state.quality_status) +
    '<a href="' + esc(evaluationLink('quality', runId)) + '">Xem Quality Check của lượt chạy</a></div>' +
    reason + findings + previous +
    '<form class="approval-form"><label class="field">Ghi chú<textarea maxlength="2000" rows="3" name="note"></textarea></label>' +
    '<div class="actions">' + Object.entries(approvalActions).map(([value, [label]]) =>
      '<button class="button' + (value === 'approved' ? ' primary' : '') + '" type="submit" value="' + value +
      '"' + (value === 'approved' && !state.can_approve ? ' disabled' : '') + '>' + esc(label) + '</button>',
    ).join('') + '</div></form><div role="status" data-approval-feedback>' +
    (feedback ? notice(feedback, tone) : '') + '</div>';
  const form = $('form', slot);
  const note = $('textarea', form);
  note.value = draft ?? (isCurrent ? decision.note : '');
  const message = $('[data-approval-feedback]', slot);
  form.addEventListener('submit', async event => {
    event.preventDefault();
    const value = event.submitter?.value;
    if (!Object.hasOwn(approvalActions, value) || event.submitter.disabled) return;
    const draft = note.value;
    note.disabled = true;
    for (const button of $$('button', form)) button.disabled = true;
    message.innerHTML = notice('Đang lưu quyết định…');
    try {
      const saved = await api(url + '/approval', { status: value, version: state.version, note: draft });
      if (slot.isConnected) renderImageApproval(slot, url, runId, onSaved, saved, 'Đã lưu quyết định kiểm duyệt.', undefined, 'success');
      onSaved();
    } catch (error) {
      if (slot.isConnected) showImageApproval(slot, url, runId, onSaved, error.message, draft);
    }
  });
}

function closeVisualZoom() {
  $('.evaluation-image-dialog[open]', visualRun)?.close();
}

function attachVisualZoom(frame, openButton) {
  const toggle = document.createElement('button');
  toggle.className = 'button evaluation-zoom';
  toggle.type = 'button';
  toggle.hidden = true;
  toggle.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<path class="evaluation-expand-icon" d="M8 4H4v4m0-4 6 6m6 10h4v-4m0 4-6-6"/>' +
    '<path class="evaluation-collapse-icon" d="M5 10h5V5m0 5L4 4m15 10h-5v5m0-5 6 6"/></svg>';
  frame.append(toggle);
  const dialog = document.createElement('dialog');
  dialog.className = 'evaluation-image-dialog';
  dialog.setAttribute('aria-label', 'Ảnh phóng to');
  frame.after(dialog);
  let opener;

  function label(expanded) {
    const text = expanded ? 'Thu nhỏ ảnh' : 'Phóng to ảnh';
    toggle.title = text;
    toggle.setAttribute('aria-label', text);
    toggle.setAttribute('aria-expanded', String(expanded));
  }

  function zoom(event) {
    if (dialog.open) {
      shrink();
      return;
    }
    opener = event.currentTarget;
    dialog.append(frame);
    label(true);
    dialog.showModal();
  }

  function restoreFrame() {
    if (!dialog.isConnected || dialog.open || frame.parentElement !== dialog) return;
    dialog.before(frame);
    label(false);
    if (opener?.getClientRects().length) opener.focus({ preventScroll: true });
  }

  function shrink() {
    dialog.close();
    restoreFrame();
  }

  dialog.addEventListener('cancel', event => {
    event.preventDefault();
    shrink();
  });
  dialog.addEventListener('close', restoreFrame);
  toggle.addEventListener('click', zoom);
  openButton.addEventListener('click', zoom);
  label(false);
  return image => {
    frame.style.setProperty('--evaluation-image-ratio', image.naturalWidth / image.naturalHeight);
    toggle.hidden = false;
    openButton.disabled = false;
  };
}

const gtIssueLabels = {
  missing_object: 'Bỏ sót', classification_error: 'Sai lớp', localization_error: 'Lệch vị trí',
  duplicate_detection: 'BBox trùng', false_detection: 'BBox dư',
};

function attachGroundTruthComparison(preview, url, frame, image, normalOverlay, imageRequestIsCurrent, autoOpen) {
  const details = document.createElement('details');
  details.className = 'evaluation-ground-truth';
  details.innerHTML = '<summary>Đối chiếu với ground truth</summary><div class="evaluation-gt-result" aria-live="polite"></div>';
  preview.append(details);
  const content = $('.evaluation-gt-result', details);
  let overlay;
  let loaded = false;

  function clearHighlight() {
    overlay?.remove();
    overlay = undefined;
    normalOverlay.removeAttribute('hidden');
    for (const button of $$('[data-gt-issue]', details)) button.setAttribute('aria-pressed', 'false');
    const reset = $('[data-gt-reset]', details);
    if (reset) reset.disabled = true;
  }

  function focusIssue(issue, data, button) {
    clearHighlight();
    if (data.width !== image.naturalWidth || data.height !== image.naturalHeight) return;
    overlay = document.createElementNS(normalOverlay.namespaceURI, 'svg');
    overlay.setAttribute('viewBox', '0 0 ' + data.width + ' ' + data.height);
    overlay.setAttribute('aria-hidden', 'true');
    overlay.classList.add('evaluation-gt-overlay');
    for (const [box, layer, title] of [[issue.ground_truth, 'truth', 'GT'], [issue.corrected, 'corrected', 'CVAT']]) {
      if (!box) continue;
      const [x1, y1, x2, y2] = box.bbox_xyxy;
      const rect = document.createElementNS(overlay.namespaceURI, 'rect');
      const label = document.createElementNS(overlay.namespaceURI, 'text');
      rect.classList.add(layer);
      label.classList.add(layer);
      for (const [key, value] of Object.entries({ x: x1, y: y1, width: x2 - x1, height: y2 - y1 })) rect.setAttribute(key, value);
      const fontSize = Math.max(14, data.width / 68);
      label.setAttribute('font-size', fontSize);
      label.setAttribute('x', x1 + 2);
      label.setAttribute('y', layer === 'truth' ? Math.max(fontSize, y1 - 3) : Math.min(data.height - 2, y2 + fontSize));
      label.textContent = title + ' #' + box.line + ' · ' + box.class_name;
      overlay.append(rect, label);
    }
    normalOverlay.setAttribute('hidden', '');
    frame.append(overlay);
    button.setAttribute('aria-pressed', 'true');
    $('[data-gt-reset]', details).disabled = false;
    frame.scrollIntoView({ block: 'nearest' });
  }

  function render(data) {
    if (!data.available) {
      content.innerHTML = notice(data.reason);
      return;
    }
    const scores = data.summary;
    const findings = Object.entries(gtIssueLabels).map(([key, label]) =>
      '<div><dt>' + esc(label) + '</dt><dd data-gt-count="' + key + '">' + number(scores[key]) + '</dd></div>',
    ).join('');
    content.innerHTML = '<p class="report-context">' + esc(data.source + ' · ' + data.split + ' · Ảnh gốc đã xác minh') +
      '</p><p>Ground truth: ' + number(scores.ground_truth_count) + ' · Sau hiệu chỉnh: ' + number(scores.corrected_count) +
      ' · TP: ' + number(scores.matched) + ' · FP: ' + number(scores.fp) + ' · FN: ' + number(scores.fn) + '</p>' +
      '<dl class="evaluation-facts">' + findings + '</dl>' +
      '<p class="report-context">Ghép cùng lớp tại IoU ≥ ' + number(data.match_iou) +
      '. Sai lớp: khác lớp nhưng IoU ≥ ' + number(data.match_iou) + '. Lệch vị trí: cùng lớp, IoU từ ' +
      number(data.min_localization_iou) + ' đến dưới ' + number(data.match_iou) +
      '. Một cặp sai lớp hoặc lệch vị trí gồm cả một FP và một FN.</p>' +
      (data.issues.length ? '<label class="field">Loại sai khác <select data-gt-filter><option value="">Tất cả</option>' +
        Object.entries(gtIssueLabels).map(([key, label]) => '<option value="' + key + '">' + esc(label) + '</option>').join('') +
        '</select></label><div data-gt-rows></div><div class="actions evaluation-gt-actions"><button class="button" type="button" data-gt-reset disabled>Bỏ đánh dấu</button>' +
        '<span class="muted">Xanh lục: ground truth · Cam: nhãn sau hiệu chỉnh</span></div>' :
        notice('Không phát hiện sai khác theo ngưỡng đối chiếu này.'));
    if (!data.issues.length) return;
    const filter = $('[data-gt-filter]', content);
    const rows = $('[data-gt-rows]', content);
    const describe = box => box ? '#' + number(box.line) + ' · ' + box.class_name : '—';
    function renderIssues() {
      clearHighlight();
      const visible = data.issues.filter(issue => !filter.value || issue.type === filter.value);
      rows.innerHTML = visible.length ? '<ul class="evaluation-gt-issues">' + visible.map((issue, index) =>
        '<li><div><strong>' + esc(gtIssueLabels[issue.type]) + '</strong><p class="muted">GT ' + esc(describe(issue.ground_truth)) +
        ' · CVAT ' + esc(describe(issue.corrected)) + (issue.iou == null ? '' : ' · IoU ' + number(issue.iou)) +
        '</p></div><button class="button" type="button" data-gt-issue="' + index + '" aria-pressed="false">Xem BBox</button></li>',
      ).join('') + '</ul>' : notice('Không có sai khác thuộc loại này.');
      for (const button of $$('[data-gt-issue]', rows)) button.addEventListener('click', () =>
        focusIssue(visible[Number(button.dataset.gtIssue)], data, button));
    }
    filter.addEventListener('change', renderIssues);
    $('[data-gt-reset]', content).addEventListener('click', clearHighlight);
    renderIssues();
  }

  async function load() {
    loaded = true;
    content.innerHTML = notice('Đang xác minh ảnh nguồn và đối chiếu ground truth…');
    try {
      const data = await api(url + '/ground-truth-comparison');
      if (details.isConnected && imageRequestIsCurrent()) render(data);
    } catch (error) {
      if (!details.isConnected || !imageRequestIsCurrent()) return;
      content.innerHTML = notice(error.message, 'error') + '<button class="button" type="button">Thử lại</button>';
      $('button', content).addEventListener('click', load);
    }
  }
  details.addEventListener('toggle', () => {
    if (!details.open) clearHighlight();
    else if (!loaded) load();
  });
  details.open = autoOpen;
  return clearHighlight;
}

function renderRunGallery(runId, requestedImage, compareGroundTruth) {
  const endpoint = runPath(runId) + '/images';
  const progressEndpoint = runPath(runId) + '/review/approvals';
  visualRun.innerHTML = panel('So sánh BBox trên ảnh',
    '<p class="muted">Chuyển nguồn BBox để xem pre-label và nhãn sau hiệu chỉnh trên cùng ảnh snapshot.</p>' +
    '<div class="approval-progress" aria-live="polite"></div>' +
    '<form class="evaluation-gallery-toolbar"><label class="field">Tìm tên ảnh <input type="search" maxlength="150"></label>' +
    '<label class="field">Trạng thái kiểm duyệt <select data-approval-filter><option value="">Tất cả trạng thái</option>' +
    Object.entries(approvalLabels).map(([status, label]) => '<option value="' + status + '">' + esc(label) + '</option>').join('') + '</select></label>' +
    '<button class="button" type="submit">Tìm ảnh</button></form>' +
    '<div class="evaluation-gallery-list" aria-live="polite"></div>' +
    '<div class="evaluation-gallery-preview" aria-live="polite"></div>');
  const form = $('form', visualRun);
  const input = $('input', form);
  const statusFilter = $('[data-approval-filter]', form);
  const progress = $('.approval-progress', visualRun);
  const list = $('.evaluation-gallery-list', visualRun);
  const preview = $('.evaluation-gallery-preview', visualRun);
  let limit = thumbnailsPerPage();
  let query = '';
  let status = '';
  let page;
  let pageOffset = 0;
  let pendingImage;
  let pageRequest = 0;
  let imageRequest = 0;
  let selectedId;
  let activeLayer = requestedImage == null ? 'prelabel' : 'corrected';
  let showBoxes = true;
  const layerClasses = new Map();

  function thumbnailsPerPage() {
    const style = getComputedStyle(list);
    const thumb = parseFloat(style.getPropertyValue('--qa-thumbnail-min'));
    const arrow = parseFloat(style.getPropertyValue('--qa-page-arrow-width'));
    const gap = parseFloat(style.getPropertyValue('--qa-thumbnail-gap'));
    const available = list.getBoundingClientRect().width - 2 * (arrow + gap);
    return Math.max(1, Math.min(100, Math.floor((available + gap) / (thumb + gap))));
  }

  const pageStart = position => Math.floor(position / limit) * limit;

  function refreshProgress() {
    if (list.isConnected) loadPage({ offset: pageOffset, preservePreview: true });
  }

  function showImage(image) {
    const request = ++imageRequest;
    closeVisualZoom();
    selectedId = image.id;
    for (const button of $$('[data-image]', list)) button.setAttribute('aria-pressed', String(Number(button.dataset.image) === selectedId));
    const url = endpoint + '/' + image.id;
    preview.innerHTML = '<div class="evaluation-gallery-toolbar evaluation-layer-toolbar">' +
      '<div class="evaluation-layer-switch" role="group" aria-label="Nguồn BBox">' +
      '<button class="button" type="button" data-layer="prelabel">BBox pre-label</button>' +
      '<button class="button" type="button" data-layer="corrected">BBox sau hiệu chỉnh</button></div>' +
      '<button class="button" type="button" data-open-zoom disabled>Mở ảnh lớn ↗</button></div>' +
      '<div class="evaluation-image-frame"><img alt="' + esc(image.name) + '"></div><div class="evaluation-image-data"></div>';
    const imageNode = $('img', preview);
    const slot = $('.evaluation-image-data', preview);
    const frame = imageNode.parentElement;
    const layerButtons = $$('[data-layer]', preview);
    const overlay = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    overlay.setAttribute('aria-hidden', 'true');
    frame.append(overlay);
    const enableZoom = attachVisualZoom(frame, $('[data-open-zoom]', preview));
    imageNode.src = url;
    const decodedImage = imageNode.decode();
    decodedImage.then(() => enableZoom(imageNode), () => {});
    const sources = new Map();
    let layerRequest = 0;
    const clearGroundTruthHighlight = attachGroundTruthComparison(preview, url, frame, imageNode, overlay,
      () => request === imageRequest, compareGroundTruth && requestedImage != null && Number(requestedImage) === image.id);

    async function renderLayer(layer) {
      activeLayer = layer;
      clearGroundTruthHighlight();
      const sequence = ++layerRequest;
      for (const button of layerButtons) button.setAttribute('aria-pressed', String(button.dataset.layer === layer));
      overlay.replaceChildren();
      const layerName = layer === 'corrected' ? 'BBox sau hiệu chỉnh' : 'BBox pre-label';
      slot.innerHTML = notice('Đang đọc ' + layerName + '…');
      if (!sources.has(layer)) sources.set(layer, api(url + (layer === 'corrected' ? '/corrected' : '/predictions')));
      const [boxes, decoded] = await Promise.allSettled([sources.get(layer), decodedImage]);
      if (request !== imageRequest || sequence !== layerRequest || !slot.isConnected) return;
      if (decoded.status === 'rejected') {
        frame.hidden = true;
        slot.innerHTML = notice('Không mở được ảnh snapshot.', 'error');
        return;
      }
      if (boxes.status === 'rejected') {
        sources.delete(layer);
        slot.innerHTML = notice(boxes.reason.message, 'warning') +
          '<button class="button" type="button">Thử tải lại BBox</button>';
        $('button', slot).addEventListener('click', () => renderLayer(layer));
        return;
      }
      const { width, height, detections, invalid_bbox_count: invalidCount } = boxes.value;
      if (width !== imageNode.naturalWidth || height !== imageNode.naturalHeight) {
        slot.innerHTML = notice('Kích thước ảnh hiển thị không khớp tọa độ BBox.', 'warning');
        return;
      }
      const warning = invalidCount > 0 ? notice('Bỏ qua ' + number(invalidCount) +
        ' BBox không hợp lệ. Xem chi tiết trong Quality Check.', 'warning') : '';
      slot.innerHTML = '<div class="evaluation-gallery-toolbar"><span class="muted">' + number(detections.length) +
        ' ' + layerName + '</span><label class="check"><input type="checkbox"' + (showBoxes ? ' checked' : '') +
        '>Hiện BBox và tên lớp</label><label class="filter-label">Lớp <select><option value="">Tất cả</option></select></label></div>' +
        (!detections.length && !invalidCount ? notice('Ảnh này không có ' + layerName + '.') : '') + warning;
      const filter = $('select', slot);
      const toggle = $('input', slot);
      const classes = new Map(detections.map(item => [item.project_id, item.class_name]));
      for (const [id, name] of classes) filter.add(new Option(name, id));
      const selectedClass = layerClasses.get(layer);
      if (selectedClass && classes.has(Number(selectedClass))) filter.value = selectedClass;
      overlay.setAttribute('viewBox', '0 0 ' + width + ' ' + height);
      const draw = () => drawImageBoxes(overlay, detections, width, filter.value, toggle.checked);
      filter.addEventListener('change', () => {
        layerClasses.set(layer, filter.value);
        draw();
      });
      toggle.addEventListener('change', () => {
        showBoxes = toggle.checked;
        draw();
      });
      draw();
    }
    for (const button of layerButtons) {
      button.addEventListener('click', () => {
        if (button.dataset.layer !== activeLayer) renderLayer(button.dataset.layer);
      });
    }
    renderLayer(activeLayer);
    const approval = document.createElement('section');
    approval.className = 'evaluation-approval';
    preview.append(approval);
    showImageApproval(approval, url, runId, refreshProgress);
  }

  function renderProgress(result) {
    const completed = result.total - result.summary.pending;
    const ratio = result.total ? ' · ' + percent(completed / result.total) : '';
    progress.innerHTML = '<div class="section-header"><h3>Tiến độ kiểm duyệt</h3><div class="actions"><span>' + number(completed) + ' / ' +
      number(result.total) + ' ảnh có quyết định' + ratio + '</span><button type="button" class="button">Làm mới</button></div></div>' +
      (result.total ? '<progress aria-label="Ảnh đã có quyết định" max="' + result.total + '" value="' + completed + '"></progress>' : '') +
      '<dl class="approval-counts">' + Object.entries(approvalLabels).map(([key, label]) =>
        '<div><dt>' + esc(label) + '</dt><dd data-approval-count="' + key + '">' + number(result.summary[key]) + '</dd></div>',
      ).join('') + '</dl>' + (result.annotation_available ? '' : '<p class="muted">Chưa nhập nhãn sau hiệu chỉnh cho lượt chạy này.</p>');
    $('button', progress).addEventListener('click', refreshProgress);
  }

  async function loadPage({ offset = 0, pageDirection, expectedImage, preservePreview = false } = {}) {
    const request = ++pageRequest;
    pageOffset = offset;
    pendingImage = expectedImage;
    page = undefined;
    if (!preservePreview) {
      ++imageRequest;
      selectedId = undefined;
      closeVisualZoom();
      preview.replaceChildren();
    }
    list.innerHTML = notice('Đang đọc danh sách ảnh…');
    if (!progress.childElementCount) progress.innerHTML = notice('Đang đọc tiến độ kiểm duyệt…');
    try {
      const params = new URLSearchParams({ offset, limit, q: query });
      if (status) params.set('status', status);
      const result = await api(progressEndpoint + '?' + params);
      if (request !== pageRequest || !list.isConnected) return;
      page = result;
      renderProgress(result);
      if (preservePreview && offset > 0 && offset >= result.count) {
        loadPage({ offset: pageStart(Math.max(0, result.count - 1)), preservePreview });
        return;
      }
      const targetImage = expectedImage == null ? page.images[0] : page.images.find(image => image.id === expectedImage);
      if (expectedImage != null && !targetImage) {
        list.innerHTML = notice('Ảnh từ liên kết không có trong snapshot của lượt chạy.', 'warning');
        return;
      }
      pendingImage = undefined;
      if (!page.images.length) {
        list.innerHTML = notice(query || status ? 'Không có ảnh khớp bộ lọc.' : 'Lượt chạy này chưa có ảnh snapshot.');
        if (preservePreview && selectedId != null) list.insertAdjacentHTML('beforeend',
          '<p class="muted">Ảnh đang xem nằm ngoài kết quả lọc.</p>');
        return;
      }
      const arrow = (direction, label, disabled) => '<button class="button evaluation-page-arrow" type="button" data-approval-page="' +
        direction + '" title="' + label + '" aria-label="' + label + '"' + (disabled ? ' disabled' : '') +
        '><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="' +
        (direction < 0 ? 'm15 18-6-6 6-6' : 'm9 18 6-6-6-6') + '"/></svg></button>';
      list.innerHTML = '<p class="muted">' + number(page.offset + 1) + '–' +
        number(page.offset + page.images.length) + ' / ' + number(page.count) + ' ảnh</p><div class="evaluation-thumbnail-pages">' +
        arrow(-1, 'Trang trước', page.offset === 0) +
        '<div class="evaluation-thumbnails">' + page.images.map(image =>
          '<button type="button" data-image="' + image.id + '" aria-pressed="' + (image.id === selectedId) +
          '" aria-label="' + esc('Xem ảnh ' + image.name + ' · ' + approvalLabels[image.status]) +
          '"><img loading="lazy" src="' + esc(endpoint + '/' + image.id) + '" alt=""><span class="pill ' + (approvalActions[image.status]?.[2] ?? '') + '">' +
          esc(approvalLabels[image.status]) + '</span></button>',
        ).join('') + '</div>' + arrow(1, 'Trang sau', page.offset + page.images.length >= page.count) + '</div>';
      for (const [i, button] of $$('[data-image]', list).entries()) button.addEventListener('click', () => showImage(page.images[i]));
      for (const button of $$('[data-approval-page]', list)) {
        button.addEventListener('click', () => {
          const direction = Number(button.dataset.approvalPage);
          loadPage({ offset: page.offset + direction * limit, pageDirection: direction, preservePreview: true });
        });
      }
      if (pageDirection) {
        const active = $('[data-approval-page="' + pageDirection + '"]:not(:disabled)', list) ?? $('[data-approval-page]:not(:disabled)', list);
        active?.focus({ preventScroll: true });
      }
      if (preservePreview && selectedId != null) {
        if (!page.images.some(image => image.id === selectedId)) list.insertAdjacentHTML('beforeend',
          '<p class="muted">Ảnh đang xem nằm ngoài trang kết quả hiện tại.</p>');
      } else if (!pageDirection) showImage(targetImage);
    } catch (error) {
      if (request !== pageRequest || !list.isConnected) return;
      progress.innerHTML = notice('Không đọc được tiến độ kiểm duyệt.', 'error');
      list.innerHTML = notice(error.message, 'error') + '<button class="button" type="button">Thử tải lại</button>';
      $('button', list).addEventListener('click', () => loadPage({ offset, pageDirection, expectedImage, preservePreview }));
    }
  }

  function applyGalleryFilters() {
    query = input.value.trim();
    status = statusFilter.value;
    loadPage();
  }

  form.addEventListener('submit', event => {
    event.preventDefault();
    applyGalleryFilters();
  });
  statusFilter.addEventListener('change', applyGalleryFilters);
  if (requestedImage != null && (!/^\d+$/.test(requestedImage) || !Number.isSafeInteger(Number(requestedImage)))) {
    list.innerHTML = notice('Mã ảnh trong liên kết không hợp lệ.', 'error');
    return;
  }
  const imageId = requestedImage == null ? undefined : Number(requestedImage);
  loadPage({ offset: pageStart(imageId ?? 0), expectedImage: imageId });
  galleryResizeObserver = new ResizeObserver(() => {
    if (!list.getClientRects().length) return;
    const nextLimit = thumbnailsPerPage();
    if (nextLimit === limit) return;
    const index = page?.images.findIndex(image => image.id === selectedId) ?? -1;
    const position = pendingImage ?? (index < 0 ? pageOffset : pageOffset + index);
    limit = nextLimit;
    loadPage({ offset: pageStart(position), expectedImage: pendingImage, preservePreview: selectedId != null });
  });
  galleryResizeObserver.observe(list);
}
