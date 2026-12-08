import { $, $$, api, cards, download, escapeHtml as esc, message, notice, number, percent, seconds, table } from './dashboard-ui.js';
import { showReports } from './dashboard-reports.js';

const form = $('#run-form');
const source = $('#source');
const limit = $('#image-limit');
const send = $('#send');
const start = $('#start');
const runList = $('#run-list');
const detail = $('#run-detail');
const cvatRun = $('#cvat-run');
const imageSelect = $('#image-select');
const preview = $('#preview');
const classFilter = $('#class-filter');
const bounds = $('#toggle-boxes');
const labels = $('#toggle-labels');
const pipelineLabels = { queued: 'Đang chờ', running: 'Đang chạy YOLO', done: 'Đã pre-label', failed: 'Lỗi inference' };
const cvatLabels = { idle: 'Chưa gửi', queued: 'Chờ gửi', uploading: 'Đang tải ảnh', importing: 'Đang nhập nhãn',
  ready: 'Sẵn sàng trên CVAT', failed: 'Lỗi gửi CVAT' };
const colors = ['#63e3a6', '#f3ca70', '#65cef3', '#f893cd', '#9e9bff', '#f39b72', '#b7e16b', '#f1e478'];
const date = new Intl.DateTimeFormat('vi-VN', { dateStyle: 'short', timeStyle: 'short' });
const svgNamespace = 'http://www.w3.org/2000/svg';
let settings;
let runs = [];
let runsLoaded = false;
let selected = sessionStorage.getItem('yolo.dashboard.run');
let page = '';
let runSequence = 0;
let galleryFor;
let gallerySequence = 0;
let imageSequence = 0;
let gallery = [];
let imageResult;
let imageIndex = 0;
let detailState;
let cvatState;
let submitting = false;
let sending = false;

const runPath = id => '/api/runs/' + encodeURIComponent(id);
const deviceName = device => /^\d+$/.test(device) ? 'GPU ' + device : (device?.toUpperCase() || 'N/A');
const status = (key, labelsByState) => '<span class="pill ' + esc(key) + '">' + esc(labelsByState[key] || 'Không rõ') + '</span>';
const logLink = run => '<a class="button" href="' + runPath(run.id) + '/log" target="_blank" rel="noopener">Nhật ký ↗</a>';

function changePage() {
  const hash = location.hash.slice(1);
  const destination = $('[data-page-link="' + CSS.escape(hash) + '"]') ? hash : 'overview';
  const previous = page;
  page = destination === 'runs' ? 'inference' : destination;
  for (const section of $$('[data-page]')) section.hidden = section.dataset.page !== page;
  for (const link of $$('[data-page-link]')) {
    if (link.dataset.pageLink === destination) link.setAttribute('aria-current', destination === 'runs' ? 'location' : 'page');
    else link.removeAttribute('aria-current');
  }
  const heading = $('[data-page="' + page + '"] h1');
  document.title = heading.textContent + ' · YOLO Pre-Annotation';
  if (page === 'inference') renderInference();
  if (destination === 'runs') {
    $('#runs').scrollIntoView();
    if (previous) $('#history-heading').focus({ preventScroll: true });
  } else if (previous && hash !== 'main') {
    window.scrollTo(0, 0);
    heading.focus({ preventScroll: true });
  }
  if (page === 'cvat') renderCvat();
  showReports(page);
}

function overview() {
  const model = settings?.model;
  const done = runs.filter(run => run.status === 'done').length;
  const failed = runs.filter(run => run.status === 'failed').length;
  const active = runs.length - done - failed;
  const sources = settings?.sources.map(row => row.label).join(' · ');
  $('#overview-metrics').innerHTML = cards([
    ['Model đang cấu hình', model?.family || 'N/A', model ? model.weights + (model.weights_present ? '' : ' · Thiếu checkpoint') : 'Đang đọc cấu hình'],
    ['Lớp mục tiêu', number(settings?.class_count), settings?.dataset || 'Taxonomy'],
    ['Lần chạy hoàn tất', runsLoaded ? number(done) : 'N/A', runsLoaded ?
      number(failed) + ' lỗi · ' + number(active) + ' đang chờ hoặc chạy' : 'Đang đọc lịch sử'],
  ]);
  $('#overview-status').innerHTML = [
    ['Nguồn ảnh', sources || (settings ? 'Chưa tìm thấy nguồn ảnh khả dụng' : 'Đang đọc cấu hình')],
    ['CVAT', settings ? (settings.cvat_configured ? 'Đã cấu hình API' : 'Chưa cấu hình token') : 'Đang đọc cấu hình'],
  ].map(([label, value]) => '<div><dt>' + label + '</dt><dd>' + esc(value) + '</dd></div>').join('');
}

function updateLimit() {
  limit.max = settings?.sources.find(item => item.id === source.value)?.max_images ?? 100;
  if (Number(limit.value) > Number(limit.max)) limit.value = limit.max;
}

function renderConfig(data) {
  settings = { ...data, sources: data.sources.filter(item => item.id !== 'pilot') };
  const model = data.model;
  const mode = model.confidence ? (model.confidence.mode === 'per_class' ? 'Per-class' : 'Global') : 'Thiếu cấu hình';
  $('#workspace-name').textContent = model.weights?.replace(/\.pt$/i, '').replace(/^yolo/i, 'YOLO') || model.family;
  $('#workspace-classes').textContent = number(data.class_count) + ' lớp mục tiêu';
  $('#model-config').innerHTML = [['Checkpoint', model.weights], ['Confidence', mode],
    ['Image size', number(model.imgsz) + ' px'], ['Batch', number(model.batch)],
    ['Device', model.device === 'auto' ? 'Tự động' : deviceName(model.device)]].map(([label, value]) =>
    '<div><dt>' + label + '</dt><dd>' + esc(value) + '</dd></div>').join('');
  send.disabled = !data.cvat_configured;
  for (const item of settings.sources) source.add(new Option(item.label, item.id));
  if (!settings.sources.length) source.add(new Option('Chưa có nguồn ảnh', ''));
  updateLimit();
  start.disabled = !source.value || !model.weights_present || !model.confidence;
  message('#form-error', !source.value ? 'Chưa có nguồn ảnh. Cấu hình thư mục bằng DASHBOARD_IMAGES_DIR.' :
    !model.weights_present ? 'Thiếu checkpoint cục bộ ' + model.weights + '.' :
      !model.confidence ? 'Kiểm tra ' + model.confidence_config + ' trước khi chạy.' : '', 'error');
  $('#connection').textContent = data.cvat_configured ?
    'Đã cấu hình API. Trạng thái gửi được ghi theo từng lần chạy.' :
    'Chưa cấu hình token. Đặt CVAT_ACCESS_TOKEN và CVAT_SERVER_URL trong file .env ở thư mục dự án rồi khởi động lại dashboard.';
  overview();
  if (page === 'cvat') renderCvat();
}

function setSelected(id) {
  selected = id;
  if (id) sessionStorage.setItem('yolo.dashboard.run', id);
  else sessionStorage.removeItem('yolo.dashboard.run');
}

function renderList() {
  const focusedId = document.activeElement?.dataset.run;
  $('#run-count').textContent = number(runs.length) + ' lần chạy';
  runList.innerHTML = runs.length ? runs.map(run => {
    const timestamp = new Date(run.created_at);
    return '<button class="run-entry" type="button" data-run="' + esc(run.id) + '" aria-pressed="' +
      (run.id === selected) + '"><strong>' + esc(run.name) + '</strong><small>' +
      esc(pipelineLabels[run.status]) + ' · ' + (Number.isNaN(timestamp.valueOf()) ? 'N/A' : date.format(timestamp)) + '</small></button>';
  }).join('') : notice('Chưa có lần chạy nào.');
  if (focusedId) $$('[data-run]', runList).find(button => button.dataset.run === focusedId)?.focus();
}

function renderInference() {
  const run = runs.find(item => item.id === selected);
  const state = JSON.stringify([runsLoaded, run, selected]);
  if (state !== detailState) {
    detailState = state;
    if (!run) {
      detail.innerHTML = notice(runsLoaded ? 'Chạy một lô ảnh hoặc chọn kết quả đã lưu.' : 'Đang đọc lịch sử chạy…');
    } else {
      const summary = run.summary;
      detail.innerHTML = '<div class="section-header"><h2 class="run-name">' + esc(run.name) + '</h2>' +
        status(run.status, pipelineLabels) + '</div><p class="muted">' + esc(run.source_label) + ' · <code>' +
        esc(run.id) + '</code></p>' +
        (summary ? '<div class="run-summary">' + [
          ['Ảnh', number(summary.images_processed)], ['BBox', number(summary.total_predictions)],
          ['Ảnh không có bbox', number(summary.images_without_predictions)],
          ['Inference', seconds(summary.wall_time_seconds)], ['Device', deviceName(summary.device)],
        ].map(([label, value]) => '<span>' + label + ' <strong>' + esc(value) + '</strong></span>').join('') + '</div>' +
        '<details class="distribution"><summary>Bbox theo lớp</summary><div>' + summary.classes.map(row =>
          '<span>' + esc(row.bdd_name) + ' <strong>' + number(row.predictions) + '</strong></span>').join('') + '</div></details>' : '') +
        (run.error ? notice(run.error, 'error') : '') +
        '<div class="actions">' + (['running', 'done', 'failed'].includes(run.status) ? logLink(run) : '') +
        (run.status === 'done' ? download(runPath(run.id) + '/export?kind=labels', 'Tải nhãn YOLO') +
          '<a class="button" href="#cvat">Xuất nhãn &amp; CVAT</a>' : '') + '</div>';
      const announcement = run.name + '. ' + pipelineLabels[run.status] + '.';
      if ($('#run-announcement').textContent !== announcement) $('#run-announcement').textContent = announcement;
    }
  }
  if (run?.status === 'done') {
    if (galleryFor !== run.id) loadGallery(run.id);
  } else {
    galleryFor = undefined;
    ++gallerySequence;
    ++imageSequence;
    $('#gallery').hidden = true;
    $('#detection-panel').hidden = true;
  }
}

function renderCvat() {
  const completed = runs.filter(run => run.status === 'done');
  const run = completed.find(item => item.id === selected) || completed[0];
  const state = JSON.stringify([settings?.cvat_configured, completed.map(item => [item.id, item.name]), run, runsLoaded]);
  if (state === cvatState) return;
  cvatState = state;
  const focused = document.activeElement?.id === 'submit-cvat';
  cvatRun.replaceChildren(...completed.map(item => new Option(item.name + ' · ' + item.id.slice(0, 8), item.id)));
  cvatRun.disabled = !run;
  if (run) cvatRun.value = run.id;
  $('#cvat-export').innerHTML = run ? '<p class="muted">Nhãn YOLO 5 cột. Confidence được lưu trong predictions.csv.</p>' +
    '<div id="cvat-downloads" class="actions overview-actions">' +
    download(runPath(run.id) + '/export?kind=cvat', 'Gói YOLO cho CVAT') +
    download(runPath(run.id) + '/export?kind=images', 'ZIP ảnh gốc') +
    download(runPath(run.id) + '/export?kind=labels', 'ZIP chỉ gồm nhãn') + '</div>' :
    notice(runsLoaded ? 'Chưa có lần chạy hoàn tất.' : 'Đang đọc lịch sử chạy…');
  if (run) addPredictionsDownload(run.id);
  const url = run?.cvat_status === 'ready' ? safeCvatUrl(run.cvat_url) : null;
  const actionable = run && ['idle', 'failed'].includes(run.cvat_status);
  const button = actionable ? '<button id="submit-cvat" class="button primary" type="button"' +
    (!settings?.cvat_configured || sending ? ' disabled' : '') + '>' +
    (run.cvat_status === 'failed' ? 'Thử gửi lại' : 'Gửi sang CVAT') + '</button>' : '';
  $('#cvat-actions').innerHTML = run ? '<div class="actions">' + status(run.cvat_status, cvatLabels) +
    (url ? '<a class="button primary" href="' + esc(url) +
      '" target="_blank" rel="noopener noreferrer">Mở trong CVAT ↗</a>' : button) + '</div>' +
    (run.cvat_error ? notice(run.cvat_error, 'error') : '') +
    (run.cvat_status === 'ready' && !url ? notice('URL task đã lưu không hợp lệ.', 'warning') : '') : '';
  if (focused) $('#submit-cvat')?.focus();
}

async function addPredictionsDownload(runId) {
  const slot = $('#cvat-downloads');
  try {
    const manifest = await api(runPath(runId) + '/images');
    if (slot.isConnected && manifest.confidence_file) {
      slot.insertAdjacentHTML('beforeend', download(runPath(runId) + '/export?kind=predictions', 'Tải predictions.csv'));
    } else if (slot.isConnected) {
      slot.parentElement.insertAdjacentHTML('beforeend', notice('Lần chạy này chưa có predictions.csv.'));
    }
  } catch (error) {
    if (slot.isConnected) slot.parentElement.insertAdjacentHTML('beforeend', notice(error.message, 'error'));
  }
}

function safeCvatUrl(value) {
  if (!value) return null;
  try {
    const url = new URL(value);
    const local = ['localhost', '127.0.0.1', '[::1]'].includes(url.hostname);
    return !url.username && !url.password && !url.search && !url.hash &&
      (url.protocol === 'https:' || local && url.protocol === 'http:') &&
      /^\/tasks\/[1-9]\d*(?:\/jobs\/[1-9]\d*)?$/.test(url.pathname) ? url.href : null;
  } catch {
    return null;
  }
}

async function loadGallery(id) {
  galleryFor = id;
  const sequence = ++gallerySequence;
  ++imageSequence;
  $('#gallery').hidden = false;
  $('#gallery-content').hidden = true;
  $('#detection-panel').hidden = true;
  $('#image-position').textContent = '';
  message('#gallery-error', 'Đang đọc danh sách ảnh…');
  try {
    const result = await api(runPath(id) + '/images');
    if (sequence !== gallerySequence) return;
    gallery = result.images;
    if (!gallery.length) {
      message('#gallery-error', 'Lần chạy chưa có ảnh trong snapshot.');
      return;
    }
    imageSelect.replaceChildren(...gallery.map(item => new Option(item.name, item.id)));
    $('#thumbnails').innerHTML = gallery.map((item, index) =>
      '<button class="thumbnail" type="button" data-index="' + index + '" aria-label="' + esc('Xem ảnh ' + item.name) +
      '"><img src="' + runPath(id) + '/images/' + item.id + '" alt="" loading="lazy"></button>').join('');
    $('#gallery-content').hidden = false;
    message('#gallery-error', '');
    showImage(0);
  } catch (error) {
    if (sequence === gallerySequence) message('#gallery-error', error.message, 'error');
  }
}

async function showImage(index) {
  const row = gallery[index];
  if (!row) return;
  imageIndex = index;
  const sequence = ++imageSequence;
  const path = runPath(galleryFor) + '/images/' + row.id;
  imageResult = undefined;
  imageSelect.value = row.id;
  $('#image-position').textContent = number(index + 1) + ' / ' + number(gallery.length);
  $('#previous-image').disabled = index === 0;
  $('#next-image').disabled = index === gallery.length - 1;
  for (const thumbnail of $$('.thumbnail')) thumbnail.setAttribute('aria-pressed', String(Number(thumbnail.dataset.index) === index));
  const thumbnail = $('.thumbnail[aria-pressed="true"]');
  if (thumbnail) {
    const strip = $('#thumbnails');
    const selectedBox = thumbnail.getBoundingClientRect();
    const stripBox = strip.getBoundingClientRect();
    strip.scrollLeft += Math.min(0, selectedBox.left - stripBox.left) + Math.max(0, selectedBox.right - stripBox.right);
  }
  $('#prediction-controls').hidden = true;
  $('#detection-panel').hidden = true;
  message('#image-message', 'Đang đọc ảnh và prediction…');

  const frame = document.createElement('div');
  frame.className = 'preview-frame';
  const img = new Image();
  img.alt = row.name;
  frame.append(img);
  preview.replaceChildren(frame);
  img.src = path;
  const [predictions, decoded] = await Promise.allSettled([api(path + '/predictions'), img.decode()]);
  if (sequence !== imageSequence) return;
  if (decoded.status === 'rejected') {
    preview.replaceChildren();
    message('#image-message', 'Không mở được ảnh gốc trong snapshot.', 'error');
    return;
  }
  if (predictions.status === 'rejected') {
    message('#image-message', predictions.reason.message, 'error');
    return;
  }
  imageResult = predictions.value;
  if (img.naturalWidth !== imageResult.width || img.naturalHeight !== imageResult.height) {
    message('#image-message', 'Kích thước ảnh hiển thị không khớp vùng tọa độ dự đoán.', 'error');
    imageResult = undefined;
    return;
  }
  const classNames = new Map(imageResult.detections.map(item => [item.project_id, item.class_name]));
  classFilter.replaceChildren(new Option('Tất cả', ''), ...[...classNames].sort((a, b) => a[0] - b[0])
    .map(([id, name]) => new Option(name, id)));
  $('#prediction-controls').hidden = !imageResult.detections.length;
  $('#detection-panel').hidden = false;
  message('#image-message', imageResult.detections.length ? '' : 'Không có prediction cho ảnh này.');
  renderDetections();
}

function svgElement(kind, attributes) {
  const element = document.createElementNS(svgNamespace, kind);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  return element;
}

function renderDetections() {
  if (!imageResult) return;
  const { width, height, detections } = imageResult;
  const matches = classFilter.value === '' ? detections : detections.filter(item => String(item.project_id) === classFilter.value);
  const frame = $('.preview-frame', preview);
  $('svg', frame)?.remove();
  const overlay = svgElement('svg', { viewBox: '0 0 ' + width + ' ' + height, 'aria-hidden': 'true' });
  const fontSize = Math.max(12, width / 66);
  for (const item of matches) {
    const [x1, y1, x2, y2] = item.bbox_xyxy;
    const color = colors[item.project_id % colors.length];
    if (bounds.checked) overlay.append(svgElement('rect', { x: x1, y: y1, width: x2 - x1, height: y2 - y1,
      fill: 'none', stroke: color, 'stroke-width': 1.7, 'vector-effect': 'non-scaling-stroke' }));
    if (bounds.checked && labels.checked) {
      const caption = item.class_name + ' ' + percent(item.confidence);
      const captionWidth = Math.min(width, (caption.length * .62 + .65) * fontSize);
      const left = Math.min(x1, width - captionWidth);
      const top = Math.max(0, y1 - fontSize * 1.25);
      overlay.append(svgElement('rect', { x: left, y: top, width: captionWidth, height: fontSize * 1.25,
        fill: '#0b1926', 'fill-opacity': .94 }));
      const text = svgElement('text', { x: left + fontSize * .3, y: top + fontSize, fill: color,
        'font-size': fontSize, 'font-weight': 700 });
      text.textContent = caption;
      overlay.append(text);
    }
  }
  frame.append(overlay);
  labels.disabled = !bounds.checked;
  $('#detection-count').textContent = number(matches.length) + ' / ' + number(detections.length) + ' bbox';
  $('#detections').innerHTML = matches.length ? table([
    ['Class', row => row.class_name], ['Confidence', row => percent(row.confidence)],
    ['BBox XYXY (px)', row => row.bbox_xyxy.map(number).join(' / ')],
  ], matches, { scrolling: true, label: 'Prediction của ảnh' }) : notice('Không có detection để hiển thị.');
}

async function refreshRuns() {
  const sequence = ++runSequence;
  const result = await api('/api/runs');
  if (sequence !== runSequence) return;
  const changed = !runsLoaded || JSON.stringify(result) !== JSON.stringify(runs);
  runs = result;
  runsLoaded = true;
  if (!runs.some(run => run.id === selected)) setSelected(runs[0]?.id || null);
  if (changed || !runList.childElementCount) {
    renderList();
    overview();
  }
  if (page === 'inference') renderInference();
  if (page === 'cvat') renderCvat();
  message('#api-error', '');
}

async function poll() {
  try {
    if (!document.hidden || !runsLoaded) await refreshRuns();
  } catch (error) {
    message('#api-error', 'Không đọc được lịch sử chạy. ' + error.message, 'error');
  } finally {
    window.setTimeout(poll, 2200);
  }
}

form.addEventListener('submit', async event => {
  event.preventDefault();
  if (submitting || start.disabled) return;
  submitting = true;
  start.disabled = true;
  message('#form-error', '');
  try {
    const run = await api('/api/runs', { name: form.elements.namedItem('name').value, source: source.value,
      image_limit: Number(limit.value), send_to_cvat: send.checked });
    setSelected(run.id);
    await refreshRuns();
    send.checked = false;
  } catch (error) {
    message('#form-error', error.message, 'error');
  } finally {
    submitting = false;
    start.disabled = false;
  }
});

runList.addEventListener('click', event => {
  const button = event.target.closest('[data-run]');
  if (!button) return;
  setSelected(button.dataset.run);
  for (const entry of $$('[data-run]', runList)) entry.setAttribute('aria-pressed', String(entry === button));
  renderInference();
});

cvatRun.addEventListener('change', () => {
  setSelected(cvatRun.value);
  message('#cvat-error', '');
  renderList();
  renderCvat();
});

$('#cvat-actions').addEventListener('click', async event => {
  const button = event.target.closest('#submit-cvat');
  if (!button || sending || !cvatRun.value) return;
  sending = true;
  button.disabled = true;
  const id = cvatRun.value;
  message('#cvat-error', '');
  try {
    await api(runPath(id) + '/cvat', {});
    await refreshRuns();
  } catch (error) {
    message('#cvat-error', error.message, 'error');
  } finally {
    sending = false;
    cvatState = undefined;
    if (page === 'cvat') renderCvat();
  }
});

source.addEventListener('change', updateLimit);
imageSelect.addEventListener('change', () => showImage(imageSelect.selectedIndex));
$('#previous-image').addEventListener('click', () => showImage(imageIndex - 1));
$('#next-image').addEventListener('click', () => showImage(imageIndex + 1));
$('#thumbnails').addEventListener('click', event => {
  const button = event.target.closest('[data-index]');
  if (button) showImage(Number(button.dataset.index));
});
for (const control of [bounds, labels, classFilter]) control.addEventListener('change', renderDetections);
window.addEventListener('hashchange', changePage);

overview();
changePage();
api('/api/config').then(renderConfig).catch(error => {
  message('#form-error', 'Không đọc được cấu hình. ' + error.message, 'error');
  $('#connection').textContent = 'Không đọc được cấu hình CVAT.';
});
poll();
