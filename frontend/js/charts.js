/**
 * Theme-aware crisp inline SVG chart generators for INR evidence visualization.
 */

const STATUS_COLOR = {
  CRITICAL_STOCKOUT: '#e11d48',
  LOW_STOCK: '#d97706',
  OVERSTOCK: '#6366f1',
  HEALTHY: '#059669',
};

function fmtK(v) {
  const num = Number(v || 0);
  const abs = Math.abs(num);
  const sign = num < 0 ? '-' : '';
  if (abs >= 10_000_000) return `${sign}₹${(abs / 10_000_000).toFixed(1)}Cr`;
  if (abs >= 100_000) return `${sign}₹${(abs / 100_000).toFixed(1)}L`;
  if (abs >= 1_000) return `${sign}₹${(abs / 1_000).toFixed(0)}k`;
  return `${sign}₹${Math.round(abs)}`;
}

function fmtInrFull(v) {
  return `₹${Number(v || 0).toLocaleString('en-IN', { maximumFractionDigits: 0 })}`;
}

export function renderMonthlyTrendChart(series = []) {
  if (!series.length) return '<div class="meta-inline">No trend data available.</div>';
  const W = 460, H = 205, padL = 64, padR = 24, padT = 22, padB = 34;
  const maxVal = Math.max(...series.map((d) => d.revenue_usd), 1) * 1.12;
  const stepX = series.length > 1 ? (W - padL - padR) / (series.length - 1) : 0;

  const yPos = (v) => padT + (H - padT - padB) * (1 - v / maxVal);
  const xPos = (i) => padL + i * stepX;

  const revPts = series.map((d, i) => `${xPos(i).toFixed(1)},${yPos(d.revenue_usd).toFixed(1)}`).join(' ');
  const profPts = series.map((d, i) => `${xPos(i).toFixed(1)},${yPos(d.gross_profit_usd).toFixed(1)}`).join(' ');
  const areaPts = `${padL},${H - padB} ${revPts} ${xPos(series.length - 1).toFixed(1)},${H - padB}`;

  const grid = [0, 0.5, 1].map((t) => {
    const val = maxVal * t;
    const y = yPos(val);
    return `
      <line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="var(--chart-grid)" stroke-dasharray="3 3" />
      <text x="${padL - 6}" y="${y + 3}" text-anchor="end" fill="var(--text-dim)" font-size="9" font-family="JetBrains Mono, monospace">${fmtK(val)}</text>
    `;
  }).join('');

  const labels = series.map((d, i) => `
    <text x="${xPos(i)}" y="${H - 10}" text-anchor="middle" fill="var(--text-muted)" font-size="9" font-family="JetBrains Mono, monospace">${d.month.slice(5)}</text>
    <circle cx="${xPos(i)}" cy="${yPos(d.revenue_usd)}" r="3.2" fill="#0d9488">
      <title>${d.month}: Revenue ${fmtInrFull(d.revenue_usd)} | Profit ${fmtInrFull(d.gross_profit_usd)} (${d.gross_margin_pct}%)</title>
    </circle>
    <circle cx="${xPos(i)}" cy="${yPos(d.gross_profit_usd)}" r="2.8" fill="#4f46e5">
      <title>${d.month}: Gross Profit ${fmtInrFull(d.gross_profit_usd)}</title>
    </circle>
  `).join('');

  return `
    <svg class="chart-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMinYMid meet">
      <defs>
        <linearGradient id="revGrad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#0d9488" stop-opacity="0.22"/>
          <stop offset="100%" stop-color="#0d9488" stop-opacity="0.01"/>
        </linearGradient>
      </defs>
      ${grid}
      <polygon points="${areaPts}" fill="url(#revGrad)" />
      <polyline points="${revPts}" fill="none" stroke="#0d9488" stroke-width="2.2" />
      <polyline points="${profPts}" fill="none" stroke="#4f46e5" stroke-width="2" />
      ${labels}
      <g transform="translate(${padL}, 9)">
        <circle cx="0" cy="0" r="3.5" fill="#0d9488"/><text x="7" y="3" fill="var(--text-muted)" font-size="9">Revenue</text>
        <circle cx="64" cy="0" r="3.5" fill="#4f46e5"/><text x="71" y="3" fill="var(--text-muted)" font-size="9">Gross Profit</text>
      </g>
    </svg>
  `;
}

function escSvg(val) {
  return String(val ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function calcLabelPad(labels = [], minPad = 68, maxPad = 148, charWidth = 6.2) {
  const longest = labels.reduce((m, s) => Math.max(m, String(s ?? '').length), 0);
  return Math.max(minPad, Math.min(maxPad, Math.round(longest * charWidth + 16)));
}

export function renderRevenueBars(items = []) {
  if (!items.length) return '<div class="meta-inline">No revenue data.</div>';
  const labels = items.map((d) => String(d.label ?? ''));
  const padL = calcLabelPad(labels, 68, 148, 6.2);
  const padR = 68, padT = 8, rowH = 24;
  const W = Math.max(460, padL + padR + 240);
  const H = padT + items.length * rowH + 8;
  const maxVal = Math.max(...items.map((d) => Number(d.value || 0)), 1);

  const bars = items.map((d, idx) => {
    const y = padT + idx * rowH;
    const val = Math.max(0, Number(d.value || 0));
    const barW = Math.max(4, ((W - padL - padR) * val) / maxVal);
    const col = STATUS_COLOR[d.status] || '#0d9488';
    const rawLbl = String(d.label ?? '');
    const lbl = rawLbl.length > 20 ? `${rawLbl.slice(0, 19)}…` : rawLbl;
    return `
      <g>
        <text x="${padL - 8}" y="${y + 13}" text-anchor="end" fill="var(--text-secondary)" font-size="9.5" font-family="JetBrains Mono, monospace">${escSvg(lbl)}</text>
        <rect x="${padL}" y="${y + 3}" width="${barW.toFixed(1)}" height="14" rx="4" fill="${col}" fill-opacity="0.88">
          <title>${escSvg(d.name || rawLbl)}: ${fmtInrFull(d.value)}${d.margin ? ` | Margin ${d.margin}%` : ''}${d.status ? ` | ${d.status}` : ''}</title>
        </rect>
        <text x="${(padL + barW + 6).toFixed(1)}" y="${y + 13}" fill="var(--text-muted)" font-size="9" font-family="JetBrains Mono, monospace">${fmtK(d.value)}</text>
      </g>
    `;
  }).join('');

  return `<svg class="chart-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMinYMid meet">${bars}</svg>`;
}

export function renderDaysOfSupplyChart(items = []) {
  if (!items.length) return '<div class="meta-inline">Enable Inventory Agent to compare Days of Supply vs Lead Time.</div>';
  const labels = items.map((d) => String(d.label ?? ''));
  const padL = calcLabelPad(labels, 68, 136, 6.2);
  const padR = 54, padT = 22, rowH = 23;
  const W = Math.max(460, padL + padR + 240);
  const H = padT + items.length * rowH + 8;
  const maxVal = Math.max(...items.map((d) => Math.max(d.dos, d.lead_time)), 40);
  const scaleX = (v) => ((W - padL - padR) * Math.min(v, maxVal)) / maxVal;

  const rows = items.map((d, idx) => {
    const y = padT + idx * rowH;
    const dosW = Math.max(2, scaleX(d.dos));
    const ltX = padL + scaleX(d.lead_time);
    const col = STATUS_COLOR[d.status] || '#0d9488';
    const rawLbl = String(d.label ?? '');
    const lbl = rawLbl.length > 18 ? `${rawLbl.slice(0, 17)}…` : rawLbl;
    return `
      <g>
        <text x="${padL - 8}" y="${y + 12}" text-anchor="end" fill="var(--text-secondary)" font-size="9.5" font-family="JetBrains Mono, monospace">${escSvg(lbl)}</text>
        <rect x="${padL}" y="${y + 3}" width="${dosW.toFixed(1)}" height="12" rx="3" fill="${col}" fill-opacity="0.88">
          <title>${escSvg(d.name)}: ${d.dos}d supply vs ${d.lead_time}d supplier lead time</title>
        </rect>
        <line x1="${ltX.toFixed(1)}" y1="${y + 1}" x2="${ltX.toFixed(1)}" y2="${y + 17}" stroke="var(--chart-lead)" stroke-width="2" />
        <text x="${(padL + Math.max(dosW, scaleX(d.lead_time)) + 6).toFixed(1)}" y="${y + 12}" fill="var(--text-muted)" font-size="9" font-family="JetBrains Mono, monospace">${d.dos}d</text>
      </g>
    `;
  }).join('');

  return `
    <svg class="chart-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMinYMid meet">
      <g transform="translate(${padL}, 10)">
        <rect x="0" y="-5" width="8" height="8" rx="2" fill="#e11d48"/><text x="12" y="2" fill="var(--text-muted)" font-size="8.5">Critical</text>
        <rect x="58" y="-5" width="8" height="8" rx="2" fill="#059669"/><text x="70" y="2" fill="var(--text-muted)" font-size="8.5">Healthy</text>
        <line x1="118" y1="-5" x2="118" y2="5" stroke="var(--chart-lead)" stroke-width="2"/><text x="124" y="2" fill="var(--text-muted)" font-size="8.5">Lead Time</text>
      </g>
      ${rows}
    </svg>
  `;
}

export function renderCategoryRegionBars(items = [], keyField = 'category') {
  if (!items.length) return '<div class="meta-inline">No breakdown data available.</div>';
  const labels = items.map((d) => String(d[keyField] ?? ''));
  const padL = calcLabelPad(labels, 88, 152, 6.0);
  const padR = 68, padT = 8, rowH = 26;
  const W = Math.max(460, padL + padR + 240);
  const H = padT + items.length * rowH + 8;
  const maxVal = Math.max(...items.map((d) => d.revenue_usd || 0), 1);
  const palette = ['#0d9488', '#4f46e5', '#0284c7', '#d97706', '#6366f1'];

  const rows = items.map((d, idx) => {
    const y = padT + idx * rowH;
    const barW = Math.max(4, ((W - padL - padR) * (d.revenue_usd || 0)) / maxVal);
    const rawLbl = String(d[keyField] ?? '');
    const lbl = rawLbl.length > 22 ? `${rawLbl.slice(0, 21)}…` : rawLbl;
    return `
      <g>
        <text x="${padL - 8}" y="${y + 15}" text-anchor="end" fill="var(--text-secondary)" font-size="10" font-family="Inter, sans-serif">${escSvg(lbl)}</text>
        <rect x="${padL}" y="${y + 4}" width="${barW.toFixed(1)}" height="15" rx="4" fill="${palette[idx % palette.length]}" fill-opacity="0.88">
          <title>${escSvg(rawLbl)}: ${fmtInrFull(d.revenue_usd || 0)} | Margin ${d.gross_margin_pct ?? 0}%</title>
        </rect>
        <text x="${(padL + barW + 6).toFixed(1)}" y="${y + 15}" fill="var(--text-muted)" font-size="9" font-family="JetBrains Mono, monospace">${fmtK(d.revenue_usd || 0)}</text>
      </g>
    `;
  }).join('');

  return `<svg class="chart-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMinYMid meet">${rows}</svg>`;
}
