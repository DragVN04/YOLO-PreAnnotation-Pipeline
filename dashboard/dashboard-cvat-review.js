import { $, api, message, number } from './dashboard-ui.js?v=cvat-review';

const runSelect = $('#review-run');
const form = $('#review-form');
const methods = form.elements.namedItem('review-method');
const file = $('#review-file');
const dropzone = $('#review-upload');
const submit = $('#review-import');
const evaluate = $('#review-evaluate');
const resultLink = $('#review-result-link');
const info = $('#review-info');
const summary = $('#review-summary');
const retry = $('#review-retry');
const maxBytes = 16 * 1024 * 1024;
const date = new Intl.DateTimeFormat('vi-VN', { dateStyle: 'short', timeStyle: 'short' });
let lookupKey;
let optionsKey;
let runKeys = new Map();
let requestId = 0;
let review;
let selectedFile;
let busyAction;
let lookupFailed = false;

const path = runId => '/api/runs/' + encodeURIComponent(runId) + '/review';
const evaluationHash = runId => '#evaluation?run=' + encodeURIComponent(runId);
const fileSize = size => size >= 1024 ** 2 ? number(size / 1024 ** 2) + ' MiB' :
  size >= 1024 ? number(size / 1024) + ' KiB' : number(size) + ' byte';

function renderSummary(annotation) {
  summary.hidden = !annotation;
  if (!annotation) return;
  const imported = new Date(annotation.imported_at);
  const method = { upload: 'File XML/ZIP', cvat: 'CVAT API' }[annotation.method];
  const fields = [
    ['Phương thức', method],
    ['Thời điểm nhập', Number.isNaN(imported.valueOf()) ? null : date.format(imported)],
    ['Ảnh đã nhập', number(annotation.image_count)],
    ['Đánh giá', annotation.evaluation ? 'Đã có kết quả' : 'Chưa đánh giá'],
  ];
  $('#review-summary-info').replaceChildren(...fields.filter(([, value]) => value != null).map(([label, value]) => {
    const item = document.createElement('div');
    const term = document.createElement('dt');
    const definition = document.createElement('dd');
    term.textContent = label;
    definition.textContent = value;
    item.append(term, definition);
    return item;
  }));
}

function render() {
  const upload = methods.value === 'upload';
  const selected = Boolean(runSelect.value);
  const annotation = review?.annotation;
  const busy = Boolean(busyAction);
  info.hidden = !review;
  dropzone.hidden = !upload;
  runSelect.disabled = busy || runSelect.options.length < 2;
  for (const method of methods) method.disabled = busy;
  file.disabled = busy || !selected || !upload;
  if (file.disabled) dropzone.classList.remove('is-dragging');
  submit.disabled = busy || !review || (upload ? !selectedFile : !review.can_fetch);
  submit.textContent = busyAction === '/upload' ? 'Đang tải và nhập file…' :
    busyAction === '/fetch' ? 'Đang lấy nhãn từ CVAT…' : upload ? 'Nhập annotation' : 'Lấy nhãn từ CVAT';
  evaluate.hidden = !annotation;
  evaluate.disabled = busy;
  evaluate.textContent = busyAction === '/evaluate' ? 'Đang đánh giá…' : 'Đánh giá và mở Evaluation & QA';
  resultLink.hidden = !annotation?.evaluation;
  resultLink.href = evaluationHash(runSelect.value);
  retry.hidden = !lookupFailed || !selected;
  retry.disabled = busy;
  $('#review-file-details').hidden = !selectedFile;
  $('#review-file-name').textContent = selectedFile?.name ?? '';
  $('#review-file-size').textContent = selectedFile ? fileSize(selectedFile.size) : '';
  const hint = !selected ? 'Chọn lượt chạy gốc trước khi nhập.' : upload
    ? 'Dùng file xuất sau khi các job hoàn tất. Dashboard kiểm tra tên ảnh, kích thước và Task ID nếu có.'
    : 'Lưu nhãn và chuyển mọi job gán nhãn của task sang Completed trước khi lấy.' +
      (review && !review.can_fetch ? ' Cần liên kết task đã sẵn sàng với đúng cấu hình CVAT đang dùng.' : '');
  if ($('#review-hint').textContent !== hint) message('#review-hint', hint, 'muted');

  if (review) {
    const taskId = review.task_id ?? annotation?.task_id;
    $('#review-run-id').textContent = runSelect.value;
    $('#review-task').textContent = taskId == null ? 'Chưa liên kết' : '#' + taskId;
    $('#review-images').textContent = number(review.image_count);
    $('#review-status').textContent = annotation ? 'Đã nhập' : 'Chờ nhập nhãn';
    $('#review-boxes').textContent = annotation ? number(annotation.bbox_count) : '—';
  }
  renderSummary(annotation);
}

async function readReview() {
  const sequence = ++requestId;
  const runId = runSelect.value;
  lookupFailed = false;
  review = undefined;
  message('#review-message', runId ? 'Đang đọc thông tin lượt chạy…' : '');
  render();
  if (!runId) return;
  try {
    const state = await api(path(runId));
    if (sequence !== requestId) return;
    review = state;
    message('#review-message', '');
  } catch (error) {
    if (sequence !== requestId) return;
    lookupFailed = true;
    message('#review-message', error.message, 'error');
  }
  render();
}

function refreshSelectedRun() {
  const key = runKeys.get(runSelect.value) ?? '';
  if (key !== lookupKey && !busyAction) {
    lookupKey = key;
    readReview();
  }
}

function clearFile() {
  selectedFile = undefined;
  file.value = '';
}

export function updateReviewRuns(runs, configured) {
  if (busyAction) return;
  const next = JSON.stringify(runs.map(run => [run.id, run.name, run.summary?.images_processed]));
  if (next !== optionsKey) {
    optionsKey = next;
    const selected = runSelect.value;
    runSelect.replaceChildren(new Option(runs.length ? 'Chọn lần chạy đã hoàn tất' : 'Chưa có lượt chạy có kết quả', ''),
      ...runs.map(run => new Option(run.name + ' · ' + number(run.summary?.images_processed) + ' ảnh · ' +
        run.id.slice(0, 8), run.id)));
    if (runs.some(run => run.id === selected)) runSelect.value = selected;
    else clearFile();
    runSelect.disabled = !runs.length;
  }
  runKeys = new Map(runs.map(run => [run.id, JSON.stringify([run.id, run.cvat_status, configured])]));
  refreshSelectedRun();
}

runSelect.addEventListener('change', () => {
  clearFile();
  refreshSelectedRun();
});
retry.addEventListener('click', readReview);
form.addEventListener('change', event => {
  if (event.target === file && file.files.length) chooseFile(file.files);
  else render();
});

function validFile(file) {
  return file && /\.(xml|zip)$/i.test(file.name) && file.size > 0 && file.size <= maxBytes;
}

function chooseFile(files) {
  const candidate = files[0];
  if (files.length !== 1 || !validFile(candidate)) {
    clearFile();
    message('#review-message', 'Chọn một file XML hoặc ZIP có dung lượng từ 1 byte đến 16 MiB.', 'error');
  } else {
    selectedFile = candidate;
    if (review) message('#review-message', '');
  }
  render();
}

dropzone.addEventListener('dragover', event => {
  if (!event.dataTransfer.types.includes('Files')) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = file.disabled ? 'none' : 'copy';
  dropzone.classList.toggle('is-dragging', !file.disabled);
});
dropzone.addEventListener('dragleave', event => {
  if (!dropzone.contains(event.relatedTarget)) dropzone.classList.remove('is-dragging');
});
dropzone.addEventListener('drop', event => {
  event.preventDefault();
  dropzone.classList.remove('is-dragging');
  if (file.disabled || !event.dataTransfer.files.length) return;
  file.value = '';
  chooseFile(event.dataTransfer.files);
});

async function perform(runId, endpoint, payload, type, pending, success) {
  busyAction = endpoint;
  message('#review-message', pending);
  render();
  try {
    review.annotation = await api(path(runId) + endpoint, payload, type);
    if (endpoint === '/upload') clearFile();
    message('#review-message', success, 'success');
    return true;
  } catch (error) {
    message('#review-message', error.message, 'error');
    return false;
  } finally {
    busyAction = undefined;
    render();
  }
}

form.addEventListener('submit', event => {
  event.preventDefault();
  if (submit.disabled) return;
  const runId = runSelect.value;
  if (methods.value === 'cvat') {
    perform(runId, '/fetch', {}, undefined, 'Đang kiểm tra job và lấy nhãn từ CVAT…', 'Đã lấy nhãn đã hiệu chỉnh.');
    return;
  }
  if (!validFile(selectedFile)) return;
  const type = /\.zip$/i.test(selectedFile.name) ? 'application/zip' : 'application/xml';
  perform(runId, '/upload', selectedFile, type, 'Đang tải và kiểm tra file annotation…', 'Đã nhập nhãn đã hiệu chỉnh.');
});

evaluate.addEventListener('click', async () => {
  if (busyAction || !review?.annotation) return;
  const runId = runSelect.value;
  const completed = await perform(runId, '/evaluate', {}, undefined, 'Đang đối chiếu bbox với pre-label…', 'Đã đánh giá lượt chạy.');
  if (completed && location.hash.split('?', 1)[0] === '#cvat' && runId === runSelect.value)
    location.hash = evaluationHash(runId);
});
