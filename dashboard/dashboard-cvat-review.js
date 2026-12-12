import { $, api, message, number } from './dashboard-ui.js?v=cvat-review';

const runSelect = $('#review-run');
const form = $('#review-form');
const methods = form.elements.namedItem('review-method');
const file = $('#review-file');
const submit = $('#review-import');
const evaluate = $('#review-evaluate');
const resultLink = $('#review-result-link');
const info = $('#review-info');
const maxBytes = 16 * 1024 * 1024;
let lookupKey;
let optionsKey;
let runKeys = new Map();
let requestId = 0;
let review;
let busy = false;

const path = () => '/api/runs/' + encodeURIComponent(runSelect.value) + '/review';
const evaluationHash = () => '#evaluation?run=' + encodeURIComponent(runSelect.value);

function render() {
  const upload = methods.value === 'upload';
  const selected = Boolean(runSelect.value);
  const ready = Boolean(review?.annotation);
  info.hidden = !review;
  $('#review-upload').hidden = !upload;
  runSelect.disabled = busy || runSelect.options.length < 2;
  for (const method of methods) method.disabled = busy;
  file.disabled = busy || !selected || !upload;
  submit.disabled = busy || !review || (upload ? !file.files.length : !review.can_fetch);
  evaluate.hidden = !ready;
  evaluate.disabled = busy;
  resultLink.hidden = !review?.annotation?.evaluation;
  resultLink.href = evaluationHash();
  message('#review-hint', !selected ? 'Chọn lượt chạy gốc trước khi nhập.' :
    !upload ? (review?.can_fetch ? 'Dashboard sẽ kiểm tra trạng thái Completed của từng job trước khi lấy nhãn.' :
      'Cần gửi lượt chạy này sang CVAT và dùng đúng cấu hình đã liên kết để lấy qua API.') :
      'Dùng file xuất sau khi hoàn tất job. Dashboard kiểm tra tên, kích thước ảnh và Task ID nếu có.', 'muted');
  if (review) {
    const taskId = review.task_id ?? review.annotation?.task_id;
    $('#review-task').textContent = taskId == null ? 'Chưa liên kết' : '#' + taskId;
    $('#review-images').textContent = number(review.image_count);
    $('#review-status').textContent = ready ? 'Đã nhập · ' + number(review.annotation.bbox_count) + ' bbox' :
      'Chờ nhập nhãn';
  }
}

async function readReview() {
  const sequence = ++requestId;
  review = undefined;
  message('#review-message', runSelect.value ? 'Đang đọc lượt chạy…' : '');
  render();
  if (!runSelect.value) return;
  try {
    const state = await api(path());
    if (sequence !== requestId) return;
    review = state;
    message('#review-message', '');
  } catch (error) {
    if (sequence === requestId) message('#review-message', error.message, 'error');
  }
  render();
}

function refreshSelectedRun() {
  const key = runKeys.get(runSelect.value) ?? '';
  if (key !== lookupKey && !busy) {
    lookupKey = key;
    readReview();
  }
}

export function updateReviewRuns(runs, configured) {
  const next = JSON.stringify(runs.map(run => [run.id, run.name, run.summary?.images_processed]));
  if (next !== optionsKey) {
    optionsKey = next;
    const selected = runSelect.value;
    runSelect.replaceChildren(new Option('Chọn lần chạy đã hoàn tất', ''),
      ...runs.map(run => new Option(run.name + ' · ' + number(run.summary?.images_processed) + ' ảnh · ' +
        run.id.slice(0, 8), run.id)));
    if (runs.some(run => run.id === selected)) runSelect.value = selected;
  }
  runKeys = new Map(runs.map(run => [run.id, JSON.stringify([run.id, run.cvat_status, configured])]));
  refreshSelectedRun();
}

runSelect.addEventListener('change', () => {
  file.value = '';
  refreshSelectedRun();
});
form.addEventListener('change', render);

async function perform(endpoint, payload, type, pending, success) {
  busy = true;
  message('#review-message', pending);
  render();
  try {
    review.annotation = await api(path() + endpoint, payload, type);
    if (endpoint === '/upload') file.value = '';
    message('#review-message', success);
    return true;
  } catch (error) {
    message('#review-message', error.message, 'error');
    return false;
  } finally {
    busy = false;
    render();
  }
}

form.addEventListener('submit', event => {
  event.preventDefault();
  if (submit.disabled) return;
  if (methods.value === 'cvat') {
    perform('/fetch', {}, undefined, 'Đang kiểm tra job và lấy nhãn từ CVAT…', 'Đã lấy nhãn đã hiệu chỉnh.');
    return;
  }
  const selected = file.files[0];
  if (!selected || !/\.(xml|zip)$/i.test(selected.name) || !selected.size || selected.size > maxBytes) {
    message('#review-message', 'Chọn file XML hoặc ZIP có dung lượng từ 1 byte đến 16 MiB.', 'error');
    return;
  }
  const type = /\.zip$/i.test(selected.name) ? 'application/zip' : 'application/xml';
  perform('/upload', selected, type, 'Đang kiểm tra và nhập file…', 'Đã nhập nhãn đã hiệu chỉnh.');
});

evaluate.addEventListener('click', async () => {
  if (busy || !review?.annotation) return;
  const destination = evaluationHash();
  const completed = await perform('/evaluate', {}, undefined, 'Đang đối chiếu bbox với pre-label…', 'Đã đánh giá lượt chạy.');
  if (completed && location.hash === '#cvat') location.hash = destination;
});
