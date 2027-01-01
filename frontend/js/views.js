/**
 * Clean, legible, query-aware renderers for AntiEngine.
 * Shows only what the user asked for, with crisp visual hierarchy and collapsible details.
 */

import {
  renderCategoryRegionBars,
  renderDaysOfSupplyChart,
  renderMonthlyTrendChart,
  renderRevenueBars,
} from './charts.js';

function esc(val) {
  return String(val ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function fmtInr(v) {
  const num = Number(v || 0);
  return `₹${num.toLocaleString('en-IN', { maximumFractionDigits: 0 })}`;
}

function fmtCompactInr(v) {
  const num = Number(v || 0);
  const abs = Math.abs(num);
  if (abs >= 10_000_000) return `₹${(num / 10_000_000).toFixed(2)} Cr`;
  if (abs >= 100_000) return `₹${(num / 100_000).toFixed(1)} L`;
  return fmtInr(num);
}

function renderSelectedChart(chart) {
  if (!chart?.data?.length) return '';
  let svg = '';
  if (chart.type === 'trend') svg = renderMonthlyTrendChart(chart.data);
  else if (chart.type === 'revenue_bars') svg = renderRevenueBars(chart.data);
  else if (chart.type === 'dos') svg = renderDaysOfSupplyChart(chart.data);
  else if (chart.type === 'region') svg = renderCategoryRegionBars(chart.data, 'region');
  else if (chart.type === 'category') svg = renderCategoryRegionBars(chart.data, 'category');
  if (!svg) return '';
  return `
    <div class="chart-card">
      <h4>${esc(chart.title)}</h4>
      ${svg}
    </div>
  `;
}

function renderCategoryCards(categories = [], metricBasis = 'revenue') {
  if (!categories.length) return '';
  return `
    <div class="category-cards-grid">
      ${categories.map((cat) => {
        const maxVal = Math.max(
          ...cat.products.map((p) => (metricBasis === 'units' ? p.units_sold : p.revenue_usd)),
          1
        );
        return `
          <div class="cat-card">
            <div class="cat-card-head">
              <div>
                <h4 class="cat-name">${esc(cat.category)}</h4>
                <span class="meta-inline">${cat.total_skus} SKUs · ${cat.category_units_sold.toLocaleString('en-IN')} units</span>
              </div>
              <span class="cat-total mono">${fmtCompactInr(cat.category_revenue_usd)}</span>
            </div>
            <div class="cat-product-list">
              ${cat.products.map((p) => {
                const raw = metricBasis === 'units' ? p.units_sold : p.revenue_usd;
                const pct = Math.max(6, Math.round((raw / maxVal) * 100));
                return `
                  <div class="ranked-row">
                    <div class="ranked-top">
                      <div class="ranked-title">
                        <span class="rank-pill">#${p.rank}</span>
                        <strong>${esc(p.name)}</strong>
                        <span class="sku-tag">${esc(p.sku)}</span>
                      </div>
                      <div class="ranked-value mono">
                        ${metricBasis === 'units' ? `${p.units_sold.toLocaleString('en-IN')} units` : fmtCompactInr(p.revenue_usd)}
                      </div>
                    </div>
                    <div class="inline-bar-track"><div class="inline-bar-fill" style="width:${pct}%"></div></div>
                    <div class="ranked-sub">
                      <span>${metricBasis === 'units' ? fmtCompactInr(p.revenue_usd) : `${p.units_sold.toLocaleString('en-IN')} units`}</span>
                      <span>${p.gross_margin_pct}% margin</span>
                      <span>${p.share_of_category_pct}% of category</span>
                    </div>
                  </div>
                `;
              }).join('')}
            </div>
          </div>
        `;
      }).join('')}
    </div>
  `;
}

function renderLeaderboardCard(title, items = [], mode = 'revenue', sortDirection = 'desc') {
  if (!items.length) return '';
  const dirText = sortDirection === 'asc' ? 'lowest first' : 'highest first';
  return `
    <div class="cat-card">
      <div class="cat-card-head">
        <h4 class="cat-name">${esc(title)}</h4>
        <span class="meta-inline">${mode === 'units' ? `Volume · ${dirText}` : `Sales · ${dirText}`}</span>
      </div>
      <div class="cat-product-list">
        ${items.map((p) => `
          <div class="ranked-row">
            <div class="ranked-top">
              <div class="ranked-title">
                <span class="rank-pill">#${p.rank}</span>
                <strong>${esc(p.name)}</strong>
                <span class="sku-tag">${esc(p.sku)}</span>
                <span class="meta-inline">${esc(p.category)}</span>
              </div>
              <div class="ranked-value mono">
                ${mode === 'units' ? `${p.units_sold.toLocaleString('en-IN')} units` : fmtCompactInr(p.revenue_usd)}
              </div>
            </div>
            <div class="inline-bar-track">
              <div class="inline-bar-fill ${mode === 'units' ? 'alt' : ''}" style="width:${Math.max(6, p.bar_pct)}%"></div>
            </div>
            <div class="ranked-sub">
              <span>${mode === 'units' ? fmtInr(p.revenue_usd) : `${p.units_sold.toLocaleString('en-IN')} units`}</span>
              <span>${p.gross_margin_pct}% margin</span>
            </div>
          </div>
        `).join('')}
      </div>
    </div>
  `;
}

function renderGenericLeaderboardCard(title, items = [], currencySymbol = '', sortDirection = 'desc') {
  if (!items.length) return '';
  const dirText = sortDirection === 'asc' ? 'lowest first' : 'highest first';
  const fmtVal = (v) => currencySymbol
    ? `${currencySymbol}${Number(v || 0).toLocaleString('en-US', { maximumFractionDigits: 2 })}`
    : Number(v || 0).toLocaleString('en-US', { maximumFractionDigits: 2 });
  return `
    <div class="cat-card">
      <div class="cat-card-head">
        <h4 class="cat-name">${esc(title)}</h4>
        <span class="meta-inline">${dirText}</span>
      </div>
      <div class="cat-product-list">
        ${items.map((p) => `
          <div class="ranked-row">
            <div class="ranked-top">
              <div class="ranked-title">
                <span class="rank-pill">#${p.rank}</span>
                <strong>${esc(p.label)}</strong>
              </div>
              <div class="ranked-value mono">${fmtVal(p.value)}</div>
            </div>
            <div class="inline-bar-track">
              <div class="inline-bar-fill ${sortDirection === 'asc' ? 'alt' : ''}" style="width:${Math.max(6, p.bar_pct || 0)}%"></div>
            </div>
            <div class="ranked-sub">
              <span>${p.count || 0} row(s)</span>
              <span>${p.share_pct ?? 0}% share</span>
            </div>
          </div>
        `).join('')}
      </div>
    </div>
  `;
}

function renderGenericBlocks(blocks = []) {
  return blocks.map((b) => {
    if (b.type === 'dual_leaderboard') {
      return `
        <div class="category-cards-grid two-col">
          ${renderGenericLeaderboardCard(b.left_title || 'Top', b.left_items || [], b.currency_symbol || '', 'desc')}
          ${renderGenericLeaderboardCard(b.right_title || 'Bottom', b.right_items || [], b.currency_symbol || '', 'asc')}
        </div>
      `;
    }
    if (b.type === 'leaderboard') {
      return `
        <div class="category-cards-grid">
          ${renderGenericLeaderboardCard(b.title || 'Ranking', b.items || [], b.currency_symbol || '', b.sort_direction || 'desc')}
        </div>
      `;
    }
    if (b.type === 'data_table' && (b.rows || []).length) {
      const cols = b.columns || Object.keys(b.rows[0]);
      return `
        <div class="card" style="margin-bottom:12px">
          <div class="card-header">
            <h4 style="margin:0;font-size:13px">${esc(b.title || 'Query Results')}</h4>
          </div>
          <div class="table-wrap" style="max-height:360px;overflow:auto">
            <table class="data-table">
              <thead>
                <tr>${cols.map((c) => `<th>${esc(c.replace(/_/g, ' '))}</th>`).join('')}</tr>
              </thead>
              <tbody>
                ${b.rows.map((row) => `
                  <tr>
                    ${cols.map((c) => {
                      const v = row[c];
                      const isNum = typeof v === 'number';
                      const text = isNum
                        ? Number(v).toLocaleString('en-US', { maximumFractionDigits: 2 })
                        : (v == null ? '—' : String(v));
                      return `<td class="${isNum ? 'mono' : ''}">${esc(text)}</td>`;
                    }).join('')}
                  </tr>
                `).join('')}
              </tbody>
            </table>
          </div>
        </div>
      `;
    }
    if (b.type === 'anomalies' && (b.items || []).length) {
      return `
        <div class="card" style="margin-bottom:12px">
          <div class="table-wrap">
            <table class="data-table">
              <thead><tr><th>Item</th><th>Type</th><th>Severity</th><th>Detail</th></tr></thead>
              <tbody>
                ${b.items.map((a) => `
                  <tr>
                    <td><strong>${esc(a.name)}</strong></td>
                    <td class="mono">${esc(a.type)}</td>
                    <td><span class="priority-badge priority-${esc(a.severity)}">${esc(a.severity)}</span></td>
                    <td class="mono">${esc(a.metric)}</td>
                  </tr>
                `).join('')}
              </tbody>
            </table>
          </div>
        </div>
      `;
    }
    return '';
  }).join('');
}

export function renderResponseView(stateSnapshot) {
  const resp = stateSnapshot?.final_response;
  if (!resp) {
    return `<div class="empty-state compact"><h3>Preparing response…</h3><p>Your answer will appear here shortly.</p></div>`;
  }

  const mode = resp.presentation_mode || 'inventory_action';
  const days = resp.time_window_days || 90;

  // 1. Concise Answer Header (headline + 1-line summary; findings collapsible)
  const findingsList = resp.key_findings || [];
  const findingsHtml = findingsList.length
    ? `
      <details class="quiet-drawer">
        <summary>
          <span class="drawer-summary-left"><span class="drawer-chevron">▸</span><span>Key Highlights (${findingsList.length})</span></span>
          <span class="meta-inline">Expand</span>
        </summary>
        <div class="drawer-body">
          <ul class="findings-clean" style="margin-top:0">${findingsList.map((f) => `<li>${esc(f)}</li>`).join('')}</ul>
        </div>
      </details>
    `
    : '';

  const headerMeta = mode === 'generic_blocks'
    ? `<span>${esc(resp.dataset_name || 'Custom Dataset')}</span><span>·</span><span>${(resp.tool_calls || []).length} tool call(s)</span>`
    : `<span>Last ${days} days</span><span>·</span><span>${(resp.tool_calls || []).length} DB queries</span>`;

  const headerHtml = `
    <div class="answer-hero">
      <div class="answer-meta">${headerMeta}</div>
      <h2 class="answer-headline">${esc(resp.headline)}</h2>
      <p class="answer-summary">${esc(resp.executive_summary)}</p>
    </div>
  `;

  // 2. Focused Main Body depending on what the user asked
  let mainContent = '';

  if (mode === 'generic_blocks') {
    mainContent += renderGenericBlocks(resp.blocks || []);
  } else if (mode === 'top_by_category') {
    mainContent += renderCategoryCards(resp.top_by_category || [], resp.metric_basis || 'revenue');
  } else if (mode === 'top_products') {
    const sortDir = resp.sort_direction || 'desc';
    const n = resp.top_n || 2;
    if (sortDir === 'both') {
      const useUnits = resp.metric_basis === 'units';
      const bestItems = useUnits ? (resp.top_overall_units || []) : (resp.top_overall_rev || []);
      const worstItems = useUnits ? (resp.bottom_overall_units || []) : (resp.bottom_overall_rev || []);
      const basisMode = useUnits ? 'units' : 'revenue';
      mainContent += `
        <div class="category-cards-grid two-col">
          ${renderLeaderboardCard(`Top ${n} Best Selling`, bestItems, basisMode, 'desc')}
          ${renderLeaderboardCard(`Bottom ${n} Worst Selling`, worstItems, basisMode, 'asc')}
        </div>
      `;
    } else {
      const rankLabel = resp.ranking_label || (sortDir === 'asc' ? 'Lowest' : 'Top');
      mainContent += `
        <div class="category-cards-grid two-col">
          ${renderLeaderboardCard(`${rankLabel} ${n} by Revenue`, resp.top_overall_rev || [], 'revenue', sortDir)}
          ${renderLeaderboardCard(`${rankLabel} ${n} by Units Sold`, resp.top_overall_units || [], 'units', sortDir)}
        </div>
      `;
    }
  }

  // KPI strip (always concise & scannable)
  if ((resp.kpis || []).length) {
    mainContent += `
      <div class="kpi-grid">
        ${resp.kpis.map((k) => `
          <div class="kpi-card tone-${esc(k.tone || 'blue')}">
            <div class="kpi-label">${esc(k.label)}</div>
            <div class="kpi-value">${esc(k.value)}</div>
            <div class="kpi-sub">${esc(k.sub || '')}</div>
          </div>
        `).join('')}
      </div>
    `;
  }

  // Expandable key highlights
  mainContent += findingsHtml;

  // Ranked Stock / Overstock Breakdown Table (collapsible to keep the main response concise)
  if ((resp.stock_check_items || []).length) {
    const critN = resp.stock_check_items.filter((i) => i.stock_status === 'CRITICAL_STOCKOUT').length;
    const allOverstock = resp.stock_check_items.every((i) => i.stock_status === 'OVERSTOCK');
    const drawerTitle = allOverstock
      ? `Overstocked Products (${resp.stock_check_items.length})`
      : `Stock Breakdown — ${esc(resp.ranking_label || 'Top')} ${resp.stock_check_items.length} Selling Products`;
    const stockSummary = allOverstock
      ? `${resp.stock_check_items.length} aging / excess SKUs`
      : (critN > 0 ? `${critN} critical · ${resp.stock_check_items.length - critN} other` : `${resp.stock_check_items.length} products`);
    mainContent += `
      <details class="quiet-drawer">
        <summary>
          <span class="drawer-summary-left"><span class="drawer-chevron">▸</span><span>${drawerTitle}</span></span>
          <span class="meta-inline">${esc(stockSummary)}</span>
        </summary>
        <div class="drawer-body flush">
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>SKU</th>
                  <th>Product</th>
                  <th>Revenue</th>
                  <th>Avail Qty</th>
                  <th>Lead Time</th>
                  <th>Days of Supply</th>
                  <th>Status</th>
                  <th>Reorder Qty</th>
                </tr>
              </thead>
              <tbody>
                ${resp.stock_check_items.map((item) => `
                  <tr>
                    <td class="mono">${item.rank}</td>
                    <td class="mono">${esc(item.sku)}</td>
                    <td>${esc(item.name)}</td>
                    <td class="mono">${fmtCompactInr(item.revenue_usd)}</td>
                    <td class="mono">${item.available_qty}</td>
                    <td class="mono">${item.lead_time_days}d</td>
                    <td class="mono">${Number(item.days_of_supply || 0).toFixed(1)}d</td>
                    <td><span class="status-tag status-${esc(item.stock_status)}">${esc(item.stock_status)}</span></td>
                    <td class="mono"><strong>${item.recommended_order_qty || '—'}</strong></td>
                  </tr>
                `).join('')}
              </tbody>
            </table>
          </div>
        </div>
      </details>
    `;
  }

  // Decisions (collapsed drawer; each recommendation expands individually!)
  if (resp.show_decisions && (resp.decisions || []).length) {
    mainContent += `
      <details class="quiet-drawer">
        <summary>
          <span class="drawer-summary-left"><span class="drawer-chevron">▸</span><span>Recommended Actions (${resp.decisions.length})</span></span>
          <span class="meta-inline">Expand</span>
        </summary>
        <div class="drawer-body">
          <div class="decision-grid">
            ${resp.decisions.map((d) => `
              <details class="decision-accordion">
                <summary>
                  <span class="decision-acc-left">
                    <span class="priority-badge priority-${esc(d.priority)}">${esc(d.priority)}</span>
                    <span class="decision-acc-title">${esc(d.title)}</span>
                  </span>
                  <span class="meta-chip impact">${esc(d.impact_label || fmtCompactInr(d.estimated_impact_usd))}</span>
                </summary>
                <div class="decision-acc-body">
                  <p class="decision-body">${esc(d.recommendation)}</p>
                  <div class="decision-meta">
                    <span class="meta-chip">${esc(d.owner)}</span>
                    <span class="meta-chip">${esc(d.timeline)}</span>
                    <span class="conf-bar-wrap">
                      ${Math.round((d.confidence || 0) * 100)}% confidence
                      <span class="conf-bar"><span class="conf-fill" style="width:${Math.round((d.confidence || 0) * 100)}%"></span></span>
                    </span>
                  </div>
                </div>
              </details>
            `).join('')}
          </div>
        </div>
      </details>
    `;
  }

  // Selected Charts (collapsible to keep the main view clean)
  const chartsToRender = (resp.selected_charts || []).length
    ? resp.selected_charts
    : [];
  if (chartsToRender.length) {
    mainContent += `
      <details class="quiet-drawer">
        <summary>
          <span class="drawer-summary-left"><span class="drawer-chevron">▸</span><span>Charts (${chartsToRender.length})</span></span>
          <span class="meta-inline">Expand</span>
        </summary>
        <div class="drawer-body">
          <div class="charts-grid ${chartsToRender.length === 1 ? 'single' : ''}">
            ${chartsToRender.map(renderSelectedChart).join('')}
          </div>
        </div>
      </details>
    `;
  }

  // 3. Quiet Collapsible Supporting Evidence Drawer (always collapsed by default)
  const evidenceItems = resp.evidence || [];
  const evidenceHtml = evidenceItems.length
    ? `
      <details class="quiet-drawer">
        <summary>
          <span class="drawer-summary-left"><span class="drawer-chevron">▸</span><span>Supporting Evidence &amp; Calculations (${evidenceItems.length} citations)</span></span>
          <span class="meta-inline">Expand</span>
        </summary>
        <div class="drawer-body">
          <div class="evidence-list">
            ${evidenceItems.map((ev) => `
              <details class="evidence-item">
                <summary>
                  <span><span class="ev-agent">${esc(ev.agent)}</span> <strong>${esc(ev.title)}</strong></span>
                  <span class="meta-inline">${esc(ev.source)}</span>
                </summary>
                <p class="ev-summary">${esc(ev.summary)}</p>
                <pre class="code-box compact">${esc(JSON.stringify(ev.metrics || {}, null, 2))}</pre>
              </details>
            `).join('')}
          </div>
        </div>
      </details>
    `
    : '';

  // 4. Compact Follow-up Suggestions
  const followUpsHtml = (resp.follow_up_suggestions || []).length
    ? `
      <div class="followup-row">
        <span class="meta-inline">Next:</span>
        ${resp.follow_up_suggestions.map((q) => `<button class="chip followup-chip" data-followup="${esc(q)}">${esc(q)}</button>`).join('')}
      </div>
    `
    : '';

  return `${headerHtml}${mainContent}${evidenceHtml}${followUpsHtml}`;
}

export function renderPlanView(stateSnapshot) {
  const plan = stateSnapshot?.plan;
  const val = stateSnapshot?.plan_validation;
  if (!plan) {
    return `<div class="empty-state compact"><h3>No plan drafted yet</h3><p>Submit a request below to inspect the task breakdown and validation gates.</p></div>`;
  }

  const tasksHtml = (plan.tasks || []).map((t) => `
    <div class="task-card">
      <div class="task-head">
        <div><code>${esc(t.task_id)}</code> <strong style="margin-left:6px">${esc(t.title)}</strong></div>
        <span class="ev-agent">${esc(t.agent)}</span>
      </div>
      <div class="meta-inline" style="margin-bottom:6px">${esc(t.description)}</div>
      ${(t.tools || []).length ? `<div class="sku-pills">${t.tools.map((tool) => `<span class="sku-pill">${esc(tool)}()</span>`).join('')}</div>` : ''}
    </div>
  `).join('');

  const checksHtml = (val?.checks || []).map((c) => `
    <div class="check-card ${c.passed ? 'pass' : 'fail'}">
      <div style="font-weight:600;margin-bottom:2px">${c.passed ? '✓' : '✗'} ${esc(c.check_name)}</div>
      <div class="meta-inline">${esc(c.detail)}</div>
    </div>
  `).join('');

  return `
    <div class="plan-grid">
      <div class="answer-hero" style="margin-bottom:0">
        <div class="answer-meta"><span>Intent: <code>${esc(plan.intent)}</code></span><span>·</span><span>${esc(plan.time_window_days)}d window</span><span>·</span><span>Attempt #${esc(stateSnapshot.plan_attempts || 1)}</span></div>
        <h3 class="answer-headline" style="font-size:15px">${esc(plan.goal)}</h3>
        <p class="answer-summary" style="font-size:12.5px">${esc(plan.rationale)}</p>
      </div>
      <div class="section-title" style="margin:4px 0 0">
        <span>Validation Audit (${val ? `${Math.round((val.score || 0) * 100)}% · ${val.is_valid ? 'PASSED' : 'FAILED'}` : 'Pending'})</span>
      </div>
      <div class="validation-list">${checksHtml}</div>
      <div class="section-title" style="margin:4px 0 0"><span>Scheduled Tasks (${(plan.tasks || []).length})</span></div>
      ${tasksHtml}
    </div>
  `;
}

export function renderMetricsTableView(stateSnapshot) {
  const rows = stateSnapshot?.analysis_results?.sku_metrics || [];
  if (!rows.length) {
    // Generic custom-dataset fallback: render SQL table rows or ranked top/bottom rows
    const sqlRows = stateSnapshot?.analysis_results?.rows || [];
    const sqlCols = stateSnapshot?.analysis_results?.columns || (sqlRows[0] ? Object.keys(sqlRows[0]) : []);
    if (sqlRows.length && sqlCols.length) {
      return `
        <div class="card">
          <div class="card-header">
            <h4 style="margin:0;font-size:13px">Query Breakdown (${sqlRows.length} row${sqlRows.length === 1 ? '' : 's'})</h4>
          </div>
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>${sqlCols.map((c) => `<th>${esc(c.replace(/_/g, ' '))}</th>`).join('')}</tr>
              </thead>
              <tbody>
                ${sqlRows.map((r) => `
                  <tr>
                    ${sqlCols.map((c) => {
                      const v = r[c];
                      const isNum = typeof v === 'number';
                      const text = isNum ? Number(v).toLocaleString('en-US', { maximumFractionDigits: 2 }) : (v == null ? '—' : String(v));
                      return `<td class="${isNum ? 'mono' : ''}">${esc(text)}</td>`;
                    }).join('')}
                  </tr>
                `).join('')}
              </tbody>
            </table>
          </div>
        </div>
      `;
    }

    const topRows = stateSnapshot?.analysis_results?.top_rows || [];
    if (topRows.length) {
      return `
        <div class="card">
          <div class="card-header">
            <h4 style="margin:0;font-size:13px">Data Breakdown (${topRows.length} items)</h4>
          </div>
          <div class="table-wrap">
            <table class="data-table">
              <thead><tr><th>#</th><th>Label</th><th>Value</th><th>Rows</th><th>Share</th></tr></thead>
              <tbody>
                ${topRows.map((r) => `
                  <tr>
                    <td class="mono">${r.rank ?? '—'}</td>
                    <td>${esc(r.label)}</td>
                    <td class="mono">${Number(r.value || 0).toLocaleString('en-US', { maximumFractionDigits: 2 })}</td>
                    <td class="mono">${r.count ?? 0}</td>
                    <td class="mono">${r.share_pct ?? 0}%</td>
                  </tr>
                `).join('')}
              </tbody>
            </table>
          </div>
        </div>
      `;
    }

    return `<div class="empty-state compact"><h3>No data breakdown yet</h3><p>Run a request to inspect structured rows, metrics, and calculations here.</p></div>`;
  }
  const hasInv = 'days_of_supply' in rows[0];
  return `
    <div class="card">
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>SKU</th>
              <th>Product</th>
              <th>Category</th>
              <th>Revenue</th>
              <th>Margin</th>
              ${hasInv ? '<th>Avail</th><th>Lead</th><th>DOS</th><th>Turn</th><th>Order Qty</th><th>ABC</th><th>Status</th>' : '<th>Units</th><th>Momentum</th>'}
            </tr>
          </thead>
          <tbody>
            ${rows.map((r) => `
              <tr>
                <td class="mono">${esc(r.sku)}</td>
                <td>${esc(r.name || r.product_name || '')}</td>
                <td>${esc(r.category || '')}</td>
                <td class="mono">${fmtInr(r.revenue_usd)}</td>
                <td class="mono">${Number(r.gross_margin_pct || 0).toFixed(1)}%</td>
                ${hasInv ? `
                  <td class="mono">${r.available_qty}</td>
                  <td class="mono">${r.lead_time_days}d</td>
                  <td class="mono">${Number(r.days_of_supply || 0).toFixed(1)}d</td>
                  <td class="mono">${Number(r.annualized_turnover || 0).toFixed(1)}x</td>
                  <td class="mono"><strong>${r.recommended_order_qty || '—'}</strong></td>
                  <td class="mono">${esc(r.abc_class)}</td>
                  <td><span class="status-tag status-${esc(r.stock_status)}">${esc(r.stock_status)}</span></td>
                ` : `
                  <td class="mono">${r.units_sold || 0}</td>
                  <td class="mono">${Number(r.momentum_pct || 0) >= 0 ? '+' : ''}${Number(r.momentum_pct || 0).toFixed(1)}%</td>
                `}
              </tr>
            `).join('')}
          </tbody>
        </table>
      </div>
    </div>
  `;
}

export function renderCheckpointsView(checkpoints = [], threadId = '') {
  if (!checkpoints.length) {
    return `<div class="empty-state compact"><h3>No checkpoints saved yet</h3><p>Checkpoints are saved after every LangGraph node into MongoDB <code>langgraph_checkpoints</code>.</p></div>`;
  }
  return `
    <div class="meta-inline" style="margin-bottom:10px">Thread: <code>${esc(threadId)}</code> · ${checkpoints.length} snapshot(s) in MongoDB</div>
    <div class="ckpt-list">
      ${checkpoints.map((c, idx) => `
        <div class="ckpt-card">
          <div class="task-head">
            <div><strong>Checkpoint #${idx + 1}</strong> <span class="meta-inline">step ${esc(c.step)} · ${esc(c.source)}</span></div>
            <span class="status-tag status-completed">${esc(c.status)}</span>
          </div>
          <div class="meta-inline">ID: <code>${esc(c.checkpoint_id)}</code></div>
          <div class="meta-inline" style="margin-top:4px">Node(s): ${(c.nodes || []).map((n) => `<code>${esc(n)}</code>`).join(' ') || 'init'} · Keys: ${(c.state_keys || []).length}</div>
        </div>
      `).join('')}
    </div>
  `;
}

export function renderHistoryTable(items = []) {
  if (!items.length) {
    return `<div class="empty-state compact"><h3>No persisted workflows yet</h3><p>Run a workflow from the Orchestrator tab — every execution is saved in MongoDB.</p></div>`;
  }
  return `
    <table class="data-table">
      <thead>
        <tr>
          <th>Workflow</th>
          <th>Query &amp; Result</th>
          <th>Status</th>
          <th>Agents</th>
          <th>Ckpts</th>
          <th>Time</th>
          <th>Created</th>
          <th>Actions</th>
        </tr>
      </thead>
      <tbody>
        ${items.map((w) => `
          <tr>
            <td class="mono" style="font-size:11px">
              <div>${esc(w.workflow_id)}</div>
              <div class="meta-inline">${esc(w.thread_id)}</div>
            </td>
            <td style="max-width:380px">
              <div style="font-weight:600;color:var(--text)">${esc(w.user_query)}</div>
              <div class="meta-inline">${esc(w.headline || '')}</div>
            </td>
            <td><span class="status-tag status-${esc(w.status)}">${esc(w.status)}</span></td>
            <td class="mono" style="font-size:11px">${(w.active_agents || []).length} active<br/><span class="meta-inline">${w.tool_call_count || 0} tools</span></td>
            <td class="mono">${w.checkpoint_count ?? 0}</td>
            <td class="mono">${w.duration_ms != null ? `${Math.round(w.duration_ms)}ms` : '—'}</td>
            <td class="meta-inline">${esc((w.created_at || '').replace('T', ' ').slice(0, 19))}</td>
            <td>
              <div style="display:flex;gap:5px;flex-wrap:wrap">
                <button class="btn btn-ghost btn-sm" data-action="open" data-wf="${esc(w.workflow_id)}">Inspect</button>
                <button class="btn btn-ghost btn-sm" data-action="continue" data-thread="${esc(w.thread_id)}">Continue</button>
                <button class="btn btn-danger btn-sm" data-action="delete" data-wf="${esc(w.workflow_id)}">Delete</button>
              </div>
            </td>
          </tr>
        `).join('')}
      </tbody>
    </table>
  `;
}

export function renderCollectionTable(collection, docs = []) {
  if (!docs.length) return `<div class="empty-state compact"><h3>No matching documents</h3><p>Try clearing your search or re-seeding sample data.</p></div>`;
  const cols = Object.keys(docs[0]).filter((k) => k !== 'updated_at');
  return `
    <table class="data-table">
      <thead>
        <tr>${cols.map((c) => `<th>${esc(c)}</th>`).join('')}</tr>
      </thead>
      <tbody>
        ${docs.map((row) => `
          <tr>
            ${cols.map((c) => {
              const v = row[c];
              const isNum = typeof v === 'number';
              const isCurrency = c.includes('usd') || c.includes('price') || c.includes('cost');
              const text = isNum && isCurrency ? fmtInr(v) : String(v ?? '');
              return `<td class="${isNum || c.includes('sku') || c.includes('_id') ? 'mono' : ''}">${esc(text)}</td>`;
            }).join('')}
          </tr>
        `).join('')}
      </tbody>
    </table>
  `;
}
