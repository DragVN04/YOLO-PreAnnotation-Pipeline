const decimal = new Intl.NumberFormat('vi-VN', { maximumFractionDigits: 2 });
const ratio = new Intl.NumberFormat('vi-VN', { style: 'percent', maximumFractionDigits: 2 });

export const $ = (selector, root = document) => root.querySelector(selector);
export const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
export const N_A = 'N/A';

export function escapeHtml(value) {
  const characters = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
  return String(value ?? '').replace(/[&<>"']/g, character => characters[character]);
}

export const hasNumber = value => typeof value === 'number' && Number.isFinite(value);
export const number = value => hasNumber(value) ? decimal.format(value) : N_A;
export const percent = value => hasNumber(value) ? ratio.format(value) : N_A;
export const points = value => percent(hasNumber(value) ? value / 100 : null);
export const seconds = value => hasNumber(value) ? number(value) + ' giây' : N_A;

export async function api(path, payload, contentType = 'application/json') {
  const options = { cache: 'no-store' };
  if (payload !== undefined) {
    options.method = 'POST';
    options.headers = { 'Content-Type': contentType };
    options.body = contentType === 'application/json' ? JSON.stringify(payload) : payload;
  }
  const response = await fetch(path, options);
  if (!response.ok) {
    const result = await response.json().catch(() => ({}));
    throw new Error(typeof result.detail === 'string' ? result.detail : 'Yêu cầu thất bại (HTTP ' + response.status + ').');
  }
  return response.json();
}

export function message(selector, text, tone = '') {
  const element = $(selector);
  element.className = ['message', tone].filter(Boolean).join(' ');
  element.textContent = text;
  element.hidden = !text;
}

export function notice(text, tone = '') {
  return '<p class="message ' + tone + '">' + escapeHtml(text) + '</p>';
}

export function cards(items) {
  return '<div class="card-grid">' + items.map(([label, value, detail]) =>
    '<div class="panel metric-card"><span class="eyebrow">' + escapeHtml(label) + '</span><strong>' +
    escapeHtml(value) + '</strong><span class="muted">' + escapeHtml(detail) + '</span></div>'
  ).join('') + '</div>';
}

export function table(columns, rows, { scrolling = false, label = 'Số liệu' } = {}) {
  if (!rows?.length) return notice('Chưa có dữ liệu đã lưu cho bảng này.');
  return '<div class="table-wrap' + (scrolling ? ' scrolling' : '') + '" tabindex="0" role="region" aria-label="' +
    escapeHtml(label) + '"><table><thead><tr>' + columns.map(([heading]) =>
      '<th scope="col">' + escapeHtml(heading) + '</th>').join('') + '</tr></thead><tbody>' +
    rows.map(row => '<tr>' + columns.map(([, read], index) => {
      const content = escapeHtml(read(row) ?? N_A);
      return index === 0 ? '<th scope="row">' + content + '</th>' : '<td>' + content + '</td>';
    }).join('') + '</tr>').join('') + '</tbody></table></div>';
}

export function panel(title, content) {
  return '<section class="panel"><h2>' + escapeHtml(title) + '</h2>' + content + '</section>';
}

export function download(url, label) {
  return '<a class="button" href="' + escapeHtml(url) + '" download>' + escapeHtml(label) + '</a>';
}
