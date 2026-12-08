import { $, api, cards, download, escapeHtml as esc, hasNumber, notice, number, panel, percent, points, seconds, table } from './dashboard-ui.js';

const titles = { evaluation: 'Baseline đã lưu', qa: 'Đối chiếu trực quan GT và pre-label',
  validation: 'Validation độc lập', calibration: 'Tập chọn ngưỡng confidence', benchmark: 'Báo cáo pilot' };
const reportDefaults = { benchmark: 'benchmark_20261206-181831' };
const profiles = { baseline: 'Baseline', global: 'Global', per_class: 'Per-class' };
const arms = { manual: 'Manual', ai_assisted: 'AI-assisted' };
const artifactNames = { report: 'Tải báo cáo Markdown', comparison: 'Tải bảng CSV', classes: 'CSV theo lớp',
  images: 'CSV theo ảnh', sweep: 'CSV sweep', profile: 'YAML Per-class', 'global-profile': 'YAML Global',
  correction: 'CSV hiệu chỉnh', index: 'CSV đối chiếu', 'plot-quality': 'Biểu đồ chất lượng',
  'plot-cost': 'Biểu đồ Correction Cost', 'plot-error': 'Biểu đồ FP và FN', 'plot-class': 'Biểu đồ F1 theo lớp',
  'plot-correction': 'Biểu đồ phân loại hiệu chỉnh', 'plot-before-after': 'Biểu đồ trước và sau hiệu chỉnh',
  'plot-timing': 'Biểu đồ thời gian thao tác' };
const fields = { ground_truth_boxes: ['GT'], predicted_boxes: ['BBox'], tp: ['TP'], fp: ['FP'], fn: ['FN'],
  precision: ['Precision', percent], recall: ['Recall', percent], f1: ['F1', percent],
  mean_tp_iou: ['Mean IoU TP', percent], ap50: ['AP50', percent], total_images: ['Ảnh'],
  global_threshold: ['Ngưỡng global'], threshold: ['Ngưỡng'], correction_cost: ['Correction Cost'],
  cost_reduction_pct: ['Giảm cost', points] };
const qualityFields = ['ground_truth_boxes', 'predicted_boxes', 'tp', 'fp', 'fn', 'precision', 'recall', 'f1', 'mean_tp_iou'];
const costFields = ['tp', 'fp', 'fn', 'precision', 'recall', 'f1', 'correction_cost'];
let catalog;

const field = key => [fields[key][0], row => (fields[key][1] || number)(row[key])];
const classColumn = ['Lớp', row => row.class_name];

function reportUrl(kind, id) {
  return '/api/reports/' + encodeURIComponent(kind) + '/' + encodeURIComponent(id);
}

function context(...parts) {
  return '<p class="report-context">' + parts.filter(Boolean).map(esc).join(' · ') + '</p>';
}

function links(kind, report, keys) {
  const available = keys.filter(key => report.artifacts.includes(key));
  if (!available.length) return notice('Chưa có file tải xuống cho báo cáo này.');
  return '<div class="actions">' + available.map(key =>
    download(reportUrl(kind, report.id) + '/artifacts/' + key + '?download=true', artifactNames[key])
  ).join('') + '</div>';
}

function plots(kind, report, keys) {
  const available = keys.filter(key => report.artifacts.includes(key));
  if (!available.length) return notice('Chưa có biểu đồ đã lưu.');
  return '<details><summary>Xem biểu đồ đã lưu</summary><div class="plot-items">' + available.map(key => {
    const url = reportUrl(kind, report.id) + '/artifacts/' + key;
    return '<figure><img loading="lazy" src="' + esc(url) + '" alt="' + esc(artifactNames[key]) +
      '"><figcaption>' + download(url + '?download=true', 'Tải ' + artifactNames[key].toLowerCase()) + '</figcaption></figure>';
  }).join('') + '</div></details>';
}

function compareChart(rows, keys, names = arms, nameField = 'arm') {
  const classes = ['series-manual', 'series-assisted'];
  return '<div class="legend">' + rows.map((row, i) =>
    '<span class="' + classes[i] + '"><i aria-hidden="true"></i>' + esc(names[row[nameField]]) + '</span>'
  ).join('') + '</div><div class="comparison-chart">' + keys.map(key =>
    '<div class="chart-group"><h3>' + esc(fields[key][0]) + '</h3>' + rows.map((row, i) => {
      const width = hasNumber(row[key]) ? Math.min(100, Math.max(0, row[key] * 100)) : 0;
      return '<div class="bar-row ' + classes[i] + '"><div class="track" aria-hidden="true"><span class="fill" style="width:' +
        width + '%"></span></div><span><span class="sr-only">' + esc(names[row[nameField]]) + ' </span>' + percent(row[key]) + '</span></div>';
    }).join('') + '</div>').join('') + '</div>';
}

function renderEvaluation(report, target) {
  const micro = report.micro;
  const columns = [['Phạm vi', row => row.scope], ...qualityFields.map(field), ['mAP50', row => percent(row.map50)]];
  const sorted = report.images || [];
  target.innerHTML =
    cards([['Precision micro', percent(micro.precision), number(micro.tp) + ' TP'],
      ['Recall micro', percent(micro.recall), number(micro.fn) + ' FN'],
      ['F1 micro', percent(micro.f1), number(report.total_images) + ' ảnh · IoU ' + number(report.iou)]]) +
    panel('Kết quả tổng thể', context(report.prediction && 'Predictions ' + report.prediction,
      report.ground_truth && 'GT ' + report.ground_truth, 'Ngưỡng confidence ' + number(report.inference.confidence_threshold),
      'Kích thước inference ' + number(report.inference.imgsz), 'Ảnh không có prediction ' + number(report.images_without_predictions)) +
      table(columns, [{ scope: 'Micro', ...micro, map50: report.map50 }, { scope: 'Macro', ...report.macro }]) +
      compareChart([{ ...micro, scope: 'micro' }, { ...report.macro, scope: 'macro' }],
        ['precision', 'recall', 'f1'], { micro: 'Micro', macro: 'Macro' }, 'scope')) +
    panel('Theo lớp', table([classColumn, ...qualityFields.map(field), field('ap50')], report.classes)) +
    panel('Theo ảnh', '<div class="sort-controls"><span class="muted">' + number(sorted.length) +
      ' bản ghi</span><label class="filter-label">Sắp xếp <select id="evaluation-sort"><option value="fn">FN giảm dần</option>' +
      '<option value="fp">FP giảm dần</option><option value="image">Tên ảnh</option></select></label></div><div id="evaluation-rows"></div>') +
    panel('Tải artifact Evaluation', links('evaluation', report, ['report', 'classes', 'images']));
  const renderRows = () => {
    const key = $('#evaluation-sort').value;
    const ordered = [...sorted].sort((a, b) => key === 'image' ? a.image.localeCompare(b.image) :
      (b[key] ?? -1) - (a[key] ?? -1) || a.image.localeCompare(b.image));
    $('#evaluation-rows').innerHTML = table([['Ảnh', row => row.image], ...qualityFields.map(field)], ordered,
      { scrolling: true, label: 'Kết quả Evaluation theo ảnh' });
  };
  $('#evaluation-sort').addEventListener('change', renderRows);
  renderRows();
}

function renderQa(report, target) {
  target.innerHTML = panel('Ảnh so sánh đã tạo bởi visualize_gt.py', context(
    'Mẫu QA riêng · ' + number(report.total_images) + ' ảnh', 'IoU ' + number(report.iou),
    report.ground_truth && 'GT ' + report.ground_truth, report.prediction && 'Predictions ' + report.prediction) +
    '<p class="muted">Ảnh đối chiếu dùng output prediction nêu trên. Chỉ xem trong QA.</p>' +
    (report.images.length ? '<label class="field">Ảnh QA <select id="qa-image"></select></label><div id="qa-preview"></div>' :
      notice('Chưa có ảnh so sánh đã lưu.')) + links('qa', report, ['index']));
  if (!report.images.length) return;
  const select = $('#qa-image');
  report.images.forEach((row, i) => select.add(new Option(row.image, i)));
  function showImage() {
    const row = report.images[Number(select.value)];
    const slot = $('#qa-preview');
    if (!row.artifact) {
      slot.innerHTML = notice('Thiếu ảnh so sánh của bản ghi này.', 'warning');
      return;
    }
    slot.innerHTML = '<figure class="qa-image"><img src="' + esc(reportUrl('qa', report.id) + '/artifacts/' + row.artifact) +
      '" alt="Đối chiếu ground truth và pre-label của ' + esc(row.image) + '"><figcaption>' +
      esc('GT ' + number(row.gt_boxes) + ' · Pred ' + number(row.predicted_boxes) + ' · TP ' + number(row.tp) +
        ' · FP ' + number(row.fp) + ' · FN ' + number(row.fn)) + '</figcaption></figure>';
    $('img', slot).addEventListener('error', () => { slot.innerHTML = notice('Không mở được ảnh đối chiếu.', 'error'); });
  }
  select.addEventListener('change', showImage);
  showImage();
}

function renderValidation(report, target) {
  target.innerHTML = panel('Các cấu hình trên tập độc lập',
    context('IoU ' + number(report.iou), report.ground_truth && 'GT ' + report.ground_truth,
      report.calibration_source && 'Ngưỡng từ ' + report.calibration_source) +
    table([['Profile', row => profiles[row.configuration]], ...['total_images', 'ground_truth_boxes', 'global_threshold',
      ...costFields, 'cost_reduction_pct'].map(field)], report.rows) +
    notice('Correction Cost là ước lượng theo trọng số. FN × ' + number(report.cost_weights.add) + ' + FP × ' +
      number(report.cost_weights.delete) + '. Time Saved được đọc riêng từ log gán nhãn.') +
    '<details><summary>Validation theo lớp</summary>' +
    table([['Profile', row => profiles[row.configuration]], classColumn, field('threshold'), ...costFields.map(field)],
      report.classes, { scrolling: true, label: 'Validation theo lớp' }) + '</details>') +
    panel('Tải artifact Validation', links('validation', report, ['report', 'comparison', 'classes']));
}

function renderCalibration(report, target) {
  target.innerHTML = panel('Ngưỡng đã chọn',
    context(number(report.total_images) + ' ảnh dùng chọn ngưỡng', 'IoU ' + number(report.iou),
      'Ngưỡng Global ' + number(report.global?.global_threshold), 'Fallback Per-class ' + number(report.per_class?.global_threshold)) +
    table([classColumn, ['GT', row => number(row.ground_truth_boxes)], ['Ngưỡng', row => number(row.selected_threshold)],
      ['Dùng fallback global', row => row.uses_global_fallback == null ? 'N/A' : row.uses_global_fallback ? 'Có' : 'Không']],
    report.class_selection)) +
    panel('Sweep ngưỡng confidence',
      table([field('threshold'), ...costFields.map(field)], report.sweep, { scrolling: true, label: 'Kết quả sweep ngưỡng' }) +
      plots('calibration', report, ['plot-quality', 'plot-cost', 'plot-error', 'plot-class'])) +
    panel('Tải artifact Calibration', links('calibration', report, ['report', 'sweep', 'classes', 'profile', 'global-profile']));
}

function renderBenchmark(report, target) {
  const rows = ['manual', 'ai_assisted'].map(arm => report.rows.find(row => row.arm === arm));
  const [manual, assisted] = rows;
  const time = report.timing;
  const total = rows.every(row => hasNumber(row.images)) ? manual.images + assisted.images : null;
  const labels = { synthetic_rows: 'dòng đánh dấu ước lượng', malformed_rows: 'dòng sai định dạng',
    incomplete_rows: 'dòng thiếu số đo', missing_images: 'ảnh thiếu log' };
  const issues = Object.entries(labels).filter(([key]) => time.issues[key] > 0)
    .map(([key, label]) => number(time.issues[key]) + ' ' + label).join(' · ');
  const correction = report.correction;
  const initial = report.before_after.initial;
  const final = report.before_after.final;
  const saved = points(time.time_saved_pct);
  const statusLabel = report.status === 'pilot_only' ? 'Pilot' : 'Báo cáo đã lưu';
  const metrics = [['Chỉ số', row => row.label], ['Manual', row => row.manual], ['AI-assisted', row => row.ai_assisted]];
  const compare = (label, key, format = number) => ({ label, manual: format(manual[key]), ai_assisted: format(assisted[key]) });
  const splitRows = [
    compare('Số ảnh', 'images'), compare('Ground truth', 'ground_truth_boxes'), compare('BBox cuối', 'predicted_boxes'),
    ...qualityFields.slice(2).map(key => compare(fields[key][0], key, fields[key][1])),
    compare('Thời gian annotation', 'annotation_seconds', seconds), compare('Thời gian review', 'review_seconds', seconds),
    compare('Tổng thời gian', 'total_seconds', seconds), compare('Thời gian mỗi ảnh', 'seconds_per_image', seconds),
    compare('Correction Rate', 'correction_rate_pct', points), compare('Acceptance Rate', 'acceptance_rate_pct', points),
    compare('Addition Rate', 'addition_rate_pct', points), { label: 'Time Saved', manual: 'N/A', ai_assisted: saved },
  ];
  target.innerHTML =
    cards([['Manual F1', percent(manual.f1), number(manual.images) + ' ảnh · ' + statusLabel],
      ['AI-assisted F1', percent(assisted.f1), number(assisted.images) + ' ảnh · ' + statusLabel],
      ['Time Saved', saved, time.verified ? 'Log thời gian gán nhãn' : 'Chưa có số đo hợp lệ']]) +
    '<div class="benchmark-layout">' +
    panel('Chất lượng gán nhãn', compareChart(rows, ['precision', 'recall', 'f1'])) +
    '<section class="panel experiment"><h2>Trạng thái thử nghiệm</h2><dl><dt>Cỡ mẫu</dt><dd>' +
    esc(statusLabel + ' · ' + number(report.pairs) + ' cặp / ' + number(total) + ' ảnh') +
    '</dd><dt>Ngưỡng ghép</dt><dd>IoU ' + number(report.iou) + '</dd><dt>Correction Rate</dt><dd>' +
    points(correction?.correction_rate_pct) + '</dd><dt>Timing</dt><dd class="timing-status">' +
    (time.verified ? 'Đã có log hợp lệ' : 'Chưa xác minh') + '</dd></dl>' +
    '<p class="muted">' + esc(issues || (time.verified ? 'Timing lấy từ log của pilot.' : 'Thiếu số đo thời gian hợp lệ.')) +
    '</p>' + links('benchmark', report, ['report']) + '</section></div>' +
    panel('Trước và sau hiệu chỉnh trên cùng ảnh AI-assisted',
      compareChart([{ ...initial, stage: 'initial' }, { ...final, stage: 'final' }], ['f1'],
        { initial: 'Pre-label', final: 'Sau hiệu chỉnh' }, 'stage') +
      context('Pre-label ' + number(correction?.initial_boxes), 'BBox cuối ' + number(correction?.final_boxes)) +
      (correction ? table([['Thay đổi', row => row[0]], ['BBox', row => number(row[1])]], [
        ['Giữ nguyên', correction.unchanged], ['Chỉnh vị trí hoặc kích thước', correction.adjusted],
        ['Đổi lớp', correction.relabelled], ['Chỉnh vị trí và đổi lớp', correction.adjusted_and_relabelled],
        ['Xóa', correction.deleted], ['Thêm', correction.added],
      ]) : notice('Chưa có phân tích hiệu chỉnh.')) +
      context('Phân loại hiệu chỉnh được suy từ hai snapshot nhãn.')) +
    panel('Chỉ số Manual và AI-assisted', table(metrics, splitRows) +
      notice('Hai nhánh dùng các ảnh khác nhau. Cỡ mẫu pilot và khác biệt cảnh hoặc thời tiết giới hạn khả năng so sánh.', 'warning') +
      notice('Recall cần xem xét, nhất là vật thể nhỏ' + (report.small_box_area_px2 == null ? '.' :
        ' dưới ' + number(report.small_box_area_px2) + ' px². ') +
        'Manual ' + percent(report.small.manual.recall) + ' (' + number(report.small.manual.fn) + ' FN)' +
        ' · AI-assisted ' + percent(report.small.ai_assisted.recall) + ' (' + number(report.small.ai_assisted.fn) + ' FN).', 'warning')) +
    panel('Tải artifact Benchmark', links('benchmark', report, ['report', 'comparison', 'classes', 'images', 'correction']) +
      plots('benchmark', report, ['plot-quality', 'plot-correction', 'plot-before-after', ...(time.verified ? ['plot-timing'] : [])]));
}

const renderers = { evaluation: renderEvaluation, qa: renderQa, validation: renderValidation,
  calibration: renderCalibration, benchmark: renderBenchmark };

async function loadReport(kind) {
  const picker = $('[data-report="' + kind + '"]');
  const target = $('#report-' + kind);
  if (picker.dataset.initialized === 'true') return;
  picker.dataset.initialized = 'true';
  picker.innerHTML = '<h2>' + esc(titles[kind]) + '</h2><p class="muted">Đang đọc danh sách…</p>';
  target.innerHTML = '';
  try {
    catalog ??= api('/api/reports').catch(error => { catalog = null; throw error; });
    const choices = (await catalog)[kind];
    if (!choices.length) {
      $('.muted', picker).textContent = 'Chưa tìm thấy báo cáo đã lưu.';
      return;
    }
    picker.innerHTML = '<div><h2>' + esc(titles[kind]) + '</h2><p class="provenance"></p></div>' +
      '<label class="field">Nguồn báo cáo <select></select></label>';
    const select = $('select', picker);
    choices.forEach(row => select.add(new Option(row.id, row.id)));
    if (choices.some(row => row.id === reportDefaults[kind])) select.value = reportDefaults[kind];
    let request = 0;
    async function selectReport() {
      const mark = ++request;
      const choice = choices.find(row => row.id === select.value);
      $('.provenance', picker).textContent = choice.source + (choice.timestamp ? ' · ' + choice.timestamp : '');
      target.innerHTML = notice('Đang đọc báo cáo đã lưu…');
      try {
        const data = await api(reportUrl(kind, choice.id));
        if (mark === request) renderers[kind](data, target);
      } catch (error) {
        if (mark === request) target.innerHTML = notice(error.message, 'error');
      }
    }
    select.addEventListener('change', selectReport);
    await selectReport();
  } catch (error) {
    delete picker.dataset.initialized;
    target.innerHTML = notice(error.message, 'error');
    $('.muted', picker).textContent = 'Không đọc được danh sách báo cáo.';
  }
}

let datasetLoaded = false;

async function loadDataset() {
  if (datasetLoaded) return;
  datasetLoaded = true;
  const target = $('#dataset-content');
  target.className = 'stack';
  target.innerHTML = notice('Đang đọc taxonomy…');
  try {
    const data = await api('/api/taxonomy');
    target.innerHTML = panel('Ánh xạ ' + data.source_dataset + ' và ' + data.model_taxonomy,
      context(data.source, data.model_family) + table([['Lớp BDD100K', row => row.bdd_name],
        ['Project ID', row => number(row.project_id)], ['Lớp COCO', row => row.model_name],
        ['COCO ID', row => number(row.model_id)]], data.classes) +
      notice('Ngoài phạm vi gán nhãn V1 · ' + data.out_of_scope.join(', '), 'warning')) +
      panel('Phân bố ground truth', data.statistics_source ?
        context(data.statistics_source) + '<label class="field">Split <select id="dataset-split"></select></label><div id="split-content"></div>' :
        notice('Chưa có báo cáo thống kê đã lưu.'));
    const split = $('#dataset-split');
    if (!split) return;
    Object.keys(data.splits).forEach(key => split.add(new Option(key, key)));
    function renderSplit() {
      const row = data.splits[split.value];
      $('#split-content').innerHTML = row ? context(row.label_file,
        number(row.records) + ' ảnh trong tập nhãn', number(row.records_with_local_image) + ' ảnh khớp trên đĩa',
        number(row.bbox_total) + ' bbox') + table([['Lớp', item => item.bdd_name],
        ['Ánh xạ', item => item.status === 'MAPPED' ? 'Trong phạm vi' : item.status === 'OUT_OF_SCOPE' ? 'Ngoài phạm vi' : item.status],
        ['Số bbox GT', item => number(item.bbox_count)]], row.classes) : notice('Chưa có split được thống kê.');
    }
    split.addEventListener('change', renderSplit);
    renderSplit();
  } catch (error) {
    datasetLoaded = false;
    target.innerHTML = notice(error.message, 'error');
  }
}

export function showReports(page) {
  if (page === 'dataset') return loadDataset();
  const views = { evaluation: ['evaluation', 'qa'], calibration: ['validation', 'calibration'], benchmark: ['benchmark'] };
  return Promise.all((views[page] || []).map(loadReport));
}
