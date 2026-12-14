import { $, notice, number, percent } from './dashboard-ui.js';

const series = [['before', 'Pre-label'], ['after', 'Sau hiệu chỉnh']];
const screenPalette = {
  background: '#111925', ink: '#e6eaf1', muted: '#a4b2c5', grid: '#303b4b', bars: ['#83a4f3', '#52d3a4'],
};
const printPalette = {
  background: '#ffffff', ink: '#17243a', muted: '#465971', grid: '#dfe6ef', bars: ['#557cce', '#31835f'],
};

function drawChart(canvas, width, height, scale, rows, meta) {
  const palette = meta ? printPalette : screenPalette;
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const context = canvas.getContext('2d');
  context.setTransform(scale, 0, 0, scale, 0, 0);
  context.fillStyle = palette.background;
  context.fillRect(0, 0, width, height);

  const compact = width < 520;
  const font = (size, weight = 400) => {
    context.font = weight + ' ' + size + 'px system-ui, sans-serif';
  };
  function text(value, x, y, color = palette.ink, align = 'left') {
    context.fillStyle = color;
    context.textAlign = align;
    context.fillText(value, x, y);
  }

  if (meta) {
    font(25, 700);
    text('Chất lượng nhãn trước và sau hiệu chỉnh', 30, 40);
    font(14);
    text(meta, 30, 69, palette.muted);
  }

  const legendY = meta ? 101 : 27;
  font(compact ? 11 : 14, 600);
  const itemWidths = series.map(([, label]) => context.measureText(label).width + 22);
  let legendX = (width - itemWidths.reduce((total, item) => total + item, 14)) / 2;
  for (const [index, [, label]] of series.entries()) {
    context.fillStyle = palette.bars[index];
    context.fillRect(legendX, legendY - 10, 13, 10);
    text(label, legendX + 19, legendY);
    legendX += itemWidths[index] + 14;
  }

  const left = compact ? 38 : 60;
  const right = width - (compact ? 10 : 26);
  const top = legendY + 28;
  const bottom = height - (meta ? 85 : 65);
  const plotHeight = bottom - top;
  const groupWidth = (right - left) / rows.length;
  font(compact ? 10 : 13);
  for (const tick of [0, 25, 50, 75, 100]) {
    const y = bottom - tick * plotHeight / 100;
    context.strokeStyle = palette.grid;
    context.beginPath();
    context.moveTo(left, y);
    context.lineTo(right, y);
    context.stroke();
    text(tick + '%', left - 6, y + 4, palette.muted, 'right');
  }

  const barWidth = Math.min(76, groupWidth * 0.31);
  const separation = Math.min(49, groupWidth * 0.26);
  for (const [index, row] of rows.entries()) {
    const center = left + (index + 0.5) * groupWidth;
    for (const [column, [key]] of series.entries()) {
      const value = row[key];
      const x = center + (column === 0 ? -separation : separation);
      const y = value == null ? bottom : bottom - value * plotHeight;
      if (value != null) {
        context.fillStyle = palette.bars[column];
        context.fillRect(x - barWidth / 2, y, barWidth, bottom - y);
      }
      font(compact ? 9 : 13, 650);
      text(value == null ? '—' : percent(value), x, y - 6, palette.ink, 'center');
    }
    font(compact ? 11 : 15, 700);
    text(row.label, center, bottom + 21, palette.ink, 'center');
    font(compact ? 10 : 13);
    text(row.differenceLabel, center, bottom + 40, palette.muted, 'center');
  }

  if (meta) {
    font(12);
    text('Chênh lệch = sau − trước, tính bằng điểm phần trăm (đpt).', 30, height - 16, palette.muted);
  }
}

export function attachGroundTruthChart(figure, button, rows, report, runId) {
  const canvas = $('canvas', figure);
  const status = $('[data-gt-png-message]', figure);
  let previousWidth;
  const observer = new ResizeObserver(([entry]) => {
    const width = Math.floor(entry.contentRect.width);
    if (width < 1 || width === previousWidth) return;
    previousWidth = width;
    drawChart(canvas, width, width < 520 ? 285 : 335, window.devicePixelRatio || 1, rows);
  });
  observer.observe(canvas.parentElement);

  button.addEventListener('click', () => {
    const image = document.createElement('canvas');
    const coverage = number(report.paired.images_compared) + ' ảnh cùng tập ground truth';
    const meta = 'Run ' + runId + ' · ' + report.source + ' ' + report.split + ' · ' + coverage +
      ' · IoU ≥ ' + number(report.match_iou);
    drawChart(image, 900, 500, 2, rows, meta);
    image.toBlob(blob => {
      if (!blob) {
        if (status.isConnected) status.innerHTML = notice('Không tạo được ảnh PNG. Vui lòng thử lại.', 'error');
        return;
      }
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = 'ground-truth-before-after-' + runId + '.png';
      document.body.append(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    }, 'image/png');
  });

  return () => observer.disconnect();
}
