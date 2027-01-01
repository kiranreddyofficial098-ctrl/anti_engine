/**
 * Main application controller for AntiEngine SPA.
 */

import {
  addWorkspaceMemory,
  createWorkspace,
  deleteWorkflow,
  deleteWorkspace,
  deleteWorkspaceMemory,
  fetchCollection,
  fetchDataOverview,
  fetchDatasetRows,
  fetchHealth,
  fetchWorkflowDetail,
  fetchWorkflows,
  fetchWorkspaceMemory,
  fetchWorkspaces,
  reseedDatabase,
  streamWorkflow,
  uploadDataset,
} from './api.js';
import { WorkflowDAG } from './dag.js';
import {
  renderCheckpointsView,
  renderCollectionTable,
  renderHistoryTable,
  renderMetricsTableView,
  renderPlanView,
  renderResponseView,
} from './views.js';

const state = {
  isRunning: false,
  activeWorkspaceId: localStorage.getItem('antiengine_workspace_id') || 'retail-demo',
  workspaces: [],
  activeThreadId: null,
  activeThreadTurns: 0,
  currentWorkflowId: null,
  lastQuery: '',
  sharedState: {},
  checkpoints: [],
  events: [],
  stateSlice: 'all',
  dataCollection: 'inventory',
  activeDatasetId: null,
  dataPage: 0,
  dataLimit: 25,
  dataSearch: '',
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

let dag;

function toast(message, kind = 'info') {
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  el.textContent = message;
  $('#toast-container').appendChild(el);
  setTimeout(() => el.remove(), 3600);
}

function setRunBadge(status, label) {
  const text = label || status;
  const el = $('#run-status-badge');
  if (el) {
    el.className = `run-status-badge ${status}`;
    el.textContent = text;
  }
  const dot = $('#rail-toggle-dot');
  if (dot) dot.className = `rail-toggle-dot ${status}`;
  const stateTxt = $('#rail-toggle-state');
  if (stateTxt) stateTxt.textContent = text;
}

function setRailCollapsed(collapsed) {
  const orch = $('#view-orchestrator');
  const toggleBtn = $('#toggle-rail-btn');
  if (!orch || !toggleBtn) return;
  orch.classList.toggle('rail-collapsed', collapsed);
  toggleBtn.setAttribute('aria-expanded', String(!collapsed));
  localStorage.setItem('antiengine_rail_collapsed', collapsed ? '1' : '0');
}

function toggleRail() {
  const orch = $('#view-orchestrator');
  const isCollapsed = orch.classList.contains('rail-collapsed');
  setRailCollapsed(!isCollapsed);
}

function updateThreadBanner() {
  const banner = $('#thread-banner');
  if (state.activeThreadId) {
    banner.classList.remove('hidden');
    $('#active-thread-id').textContent = state.activeThreadId;
    $('#active-thread-turns').textContent =
      state.activeThreadTurns > 0 ? `(${state.activeThreadTurns} prior turn${state.activeThreadTurns > 1 ? 's' : ''} in MongoDB)` : '(new thread)';
  } else {
    banner.classList.add('hidden');
  }
}

function switchView(viewName) {
  $$('.nav-tab').forEach((t) => t.classList.toggle('active', t.dataset.view === viewName));
  $$('.view').forEach((v) => v.classList.toggle('active', v.id === `view-${viewName}`));
  if (viewName === 'history') loadHistory();
  if (viewName === 'data') loadDataTab();
}

function switchSubtab(name) {
  $$('.panel-tab').forEach((t) => t.classList.toggle('active', t.dataset.subtab === name));
  $$('.subview').forEach((v) => v.classList.toggle('active', v.id === `subview-${name}`));
}

const NODE_DISPLAY_NAMES = {
  input: 'User Input',
  planner: 'Planner',
  validator: 'Validator',
  research: 'Research',
  sales_research: 'Research',
  inventory_research: 'Research',
  data_research: 'Research',
  analysis: 'Analysis',
  decision: 'Decision',
  response: 'Response',
  system: 'System',
};

const EVENT_TYPE_LABELS = {
  workflow_started: 'Started',
  workflow_completed: 'Completed',
  workflow_failed: 'Error',
  node_start: 'Started',
  node_end: 'Finished',
  tool_call: 'Tool',
  tool_result: 'Result',
  checkpoint: 'Saved',
  info: 'Info',
};

function mapDagNodeId(nodeId) {
  if (nodeId === 'sales_research' || nodeId === 'inventory_research' || nodeId === 'data_research') {
    return 'research';
  }
  return nodeId;
}

function appendTraceEvent(ev) {
  const list = $('#trace-list');
  const empty = list.querySelector('.empty-trace');
  if (empty) empty.remove();

  const item = document.createElement('div');
  const mappedNode = mapDagNodeId(ev.node || 'system');
  const nodeClass = mappedNode ? `node-${mappedNode}` : '';
  const typeClass = `type-${ev.type}`;
  item.className = `trace-item ${nodeClass} ${typeClass}`;
  const timeStr = (ev.timestamp || '').slice(11, 19);
  const dur = ev.duration_ms != null ? ` · ${Math.round(ev.duration_ms)}ms` : '';
  const nodeLabel = NODE_DISPLAY_NAMES[ev.node] || ev.node || 'System';
  const typeLabel = EVENT_TYPE_LABELS[ev.type] || ev.type;
  item.innerHTML = `
    <div class="trace-head">
      <span class="trace-tag">${escapeHtml(nodeLabel)} · ${escapeHtml(typeLabel)}</span>
      <span class="trace-time">${timeStr}${dur}</span>
    </div>
    <div class="trace-msg">${escapeHtml(ev.message || '')}</div>
  `;
  list.appendChild(item);
  list.scrollTop = list.scrollHeight;
  $('#trace-count').textContent = `${state.events.length} event${state.events.length === 1 ? '' : 's'}`;
}

function escapeHtml(s) {
  return String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

function renderStateFilterPills() {
  const container = $('#state-filters');
  if (!container) return;
  const preferredOrder = [
    'plan',
    'plan_validation',
    'sales_data',
    'inventory_data',
    'analysis_results',
    'decisions',
    'evidence',
    'prior_memory',
  ];
  const presentKeys = preferredOrder.filter((k) => {
    const val = state.sharedState?.[k];
    if (val == null) return false;
    if (Array.isArray(val)) return val.length > 0;
    if (typeof val === 'object') return Object.keys(val).length > 0;
    return true;
  });
  if (state.stateSlice !== 'all' && !presentKeys.includes(state.stateSlice)) {
    state.stateSlice = 'all';
  }
  const pills = ['all', ...presentKeys];
  container.innerHTML = pills.map((k) => (
    `<button class="filter-pill ${state.stateSlice === k ? 'active' : ''}" data-slice="${escapeHtml(k)}">${k === 'all' ? 'All' : escapeHtml(k)}</button>`
  )).join('');
  container.querySelectorAll('.filter-pill').forEach((pill) => {
    pill.addEventListener('click', () => {
      state.stateSlice = pill.dataset.slice;
      renderStateFilterPills();
      renderSharedStateJson();
    });
  });
}

function renderSharedStateJson() {
  const src = state.stateSlice === 'all' ? state.sharedState : (state.sharedState?.[state.stateSlice] ?? null);
  $('#shared-state-json').textContent = JSON.stringify(src, null, 2);
}

function renderAllSubtabs() {
  const respContainer = $('#subview-response');
  respContainer.innerHTML = renderResponseView(state.sharedState);
  respContainer.querySelectorAll('.followup-chip').forEach((btn) => {
    btn.addEventListener('click', () => {
      $('#query-input').value = btn.dataset.followup;
      runWorkflow(btn.dataset.followup);
    });
  });

  $('#subview-plan').innerHTML = renderPlanView(state.sharedState);
  $('#subview-metrics').innerHTML = renderMetricsTableView(state.sharedState);
  $('#subview-checkpoints').innerHTML = renderCheckpointsView(state.checkpoints, state.currentWorkflowId || state.activeThreadId || '');
  $('#ckpt-count').textContent = String(state.checkpoints.length);
  renderStateFilterPills();
  renderSharedStateJson();
}

function inspectNode(nodeId) {
  const panel = $('#node-inspector');
  const title = $('#inspector-title');
  const summaryEl = $('#inspector-summary');
  const box = $('#inspector-json');
  const s = state.sharedState || {};
  const map = {
    input: {
      summary: s.user_query ? `Question: "${s.user_query}" (${(s.prior_memory || []).length} prior turn(s)).` : 'Waiting for a request.',
      data: { user_query: s.user_query, thread_id: s.thread_id, prior_memory: s.prior_memory },
    },
    planner: {
      summary: s.plan ? `Planned intent "${s.plan.intent}" with ${(s.plan.tasks || []).length} task(s).` : 'No plan drafted yet.',
      data: { plan_attempts: s.plan_attempts, plan: s.plan },
    },
    validator: {
      summary: s.plan_validation ? (s.plan_validation.feedback || `Validation score: ${Math.round((s.plan_validation.score || 0) * 100)}%`) : 'Validation has not run yet.',
      data: s.plan_validation,
    },
    research: {
      summary: s.agent_outputs?.data_research
        ? `Returned ${s.agent_outputs.data_research.row_count ?? 0} row(s) across ${(s.agent_outputs.data_research.tables || []).length || 1} table(s).`
        : (s.sales_data?.summary || s.inventory_data?.summary
          ? `Sales txns: ${s.sales_data?.summary?.transaction_count ?? 0}, Inventory SKUs: ${s.inventory_data?.summary?.sku_count ?? 0}.`
          : 'No data queried yet.'),
      data: s.agent_outputs?.data_research || {
        sales_research: s.agent_outputs?.sales_research || s.sales_data?.summary,
        inventory_research: s.agent_outputs?.inventory_research || s.inventory_data?.summary,
      },
    },
    analysis: {
      summary: s.analysis_results?.sql
        ? `Ran SQL query returning ${(s.analysis_results.rows || []).length} row(s).`
        : (s.analysis_results?.summary
          ? `Analyzed ${s.analysis_results.summary.row_count ?? 0} row(s).`
          : (s.analysis_results?.portfolio_kpis
            ? `Computed KPIs across ${s.analysis_results.portfolio_kpis.sku_count ?? 0} SKU(s).`
            : 'No calculations run yet.')),
      data: s.analysis_results?.portfolio_kpis || s.analysis_results?.summary || s.analysis_results,
    },
    decision: {
      summary: s.decision_summary || ((s.decisions || []).length ? `Created ${s.decisions.length} recommendation(s).` : 'Skipped (no recommendations requested).'),
      data: { summary: s.decision_summary, decisions: s.decisions },
    },
    response: {
      summary: s.final_response?.headline || 'Response not generated yet.',
      data: { headline: s.final_response?.headline, mode: s.final_response?.presentation_mode, kpis: s.final_response?.kpis },
    },
  };
  const info = map[nodeId] || { summary: 'No details recorded for this step yet.', data: {} };
  title.textContent = `${NODE_DISPLAY_NAMES[nodeId] || nodeId} — Details`;
  if (summaryEl) summaryEl.textContent = info.summary;
  box.textContent = JSON.stringify(info.data ?? {}, null, 2);
  panel.classList.remove('hidden');
}

function handleStreamEvent(type, ev) {
  state.events.push(ev);
  appendTraceEvent(ev);

  if (type === 'workflow_started') {
    state.currentWorkflowId = ev.data?.workflow_id || null;
    state.activeThreadId = ev.data?.thread_id || state.activeThreadId;
    state.sharedState = {
      workflow_id: state.currentWorkflowId,
      thread_id: state.activeThreadId,
      user_query: state.lastQuery,
      llm_mode: ev.data?.llm_mode,
      status: 'running',
    };
    dag.setNodeState('input', { status: 'completed', duration_ms: 1 });
    $('#workflow-meta-inline').textContent = `${state.currentWorkflowId} · thread ${state.activeThreadId}`;
    renderSharedStateJson();
  } else if (type === 'node_start' && ev.node) {
    dag.setNodeState(mapDagNodeId(ev.node), { status: 'running' });
  } else if (type === 'tool_call' && ev.node) {
    dag.incrementToolCount(mapDagNodeId(ev.node));
  } else if (type === 'node_end' && ev.node) {
    dag.setNodeState(mapDagNodeId(ev.node), {
      status: ev.status === 'retrying' ? 'retrying' : 'completed',
      duration_ms: ev.duration_ms,
    });
    if (ev.node === 'planner' && ev.data?.plan) {
      state.sharedState.plan = ev.data.plan;
      state.sharedState.plan_attempts = ev.data.attempt || 1;
      $('#subview-plan').innerHTML = renderPlanView(state.sharedState);
    }
    if (ev.node === 'validator' && ev.data?.validation) {
      state.sharedState.plan_validation = ev.data.validation;
      const skipped = ev.data.skipped_agents || [];
      const active = ev.data.active_agents || [];
      for (const s of skipped) {
        const mapped = mapDagNodeId(s);
        if (mapped === 'research') {
          const researchStillActive = active.some((a) => mapDagNodeId(a) === 'research');
          if (!researchStillActive) dag.setNodeState('research', { status: 'skipped' });
        } else {
          dag.setNodeState(mapped, { status: 'skipped' });
        }
      }
      $('#subview-plan').innerHTML = renderPlanView(state.sharedState);
    }
    renderStateFilterPills();
    renderSharedStateJson();
  } else if (type === 'checkpoint') {
    const step = ev.data?.step || state.checkpoints.length + 1;
    $('#ckpt-count').textContent = String(step);
  } else if (type === 'workflow_completed') {
    state.sharedState = ev.data?.state_snapshot || state.sharedState;
    state.checkpoints = ev.data?.checkpoints || [];
    state.activeThreadTurns += 1;

    // Sync final DAG node colors (green for completed active agents, muted for skipped)
    dag.setNodeState('input', { status: 'completed' });
    const mappedActive = new Set((state.sharedState.active_agents || []).map(mapDagNodeId));
    for (const n of mappedActive) {
      const tr = (state.sharedState.trace || []).find((t) => mapDagNodeId(t.node) === n);
      dag.setNodeState(n, { status: 'completed', ...(tr?.duration_ms != null ? { duration_ms: tr.duration_ms } : {}) });
    }
    for (const n of state.sharedState.skipped_agents || []) {
      const mapped = mapDagNodeId(n);
      if (!mappedActive.has(mapped)) dag.setNodeState(mapped, { status: 'skipped' });
    }
    // Count tool calls per node
    const toolCounts = {};
    for (const tc of state.sharedState.tool_calls || []) {
      const key = mapDagNodeId(tc.agent);
      toolCounts[key] = (toolCounts[key] || 0) + 1;
    }
    for (const [k, v] of Object.entries(toolCounts)) dag.setNodeState(k, { tool_count: v });

    setRunBadge('completed', 'Completed');
    $('#workflow-meta-inline').textContent =
      `${state.currentWorkflowId} · ${Math.round(ev.duration_ms || 0)}ms · ${state.checkpoints.length} ckpts saved`;
    saveSessionToStorage();
    updateThreadBanner();
    renderAllSubtabs();
    refreshHistoryCount();
    toast(`Workflow completed in ${Math.round(ev.duration_ms || 0)}ms & persisted to MongoDB`, 'ok');
  } else if (type === 'workflow_failed') {
    setRunBadge('failed', 'Failed');
    toast(`Workflow failed: ${ev.data?.error || 'unknown error'}`, 'err');
  }
}

function getActiveWorkspace() {
  return state.workspaces.find((w) => w.workspace_id === state.activeWorkspaceId) || state.workspaces[0] || null;
}

function renderWorkspaceChips(ws) {
  const container = $('#preset-chips');
  if (!container || !ws) return;
  const chips = (ws.prompt_chips || []).slice(0, 4);
  container.innerHTML = chips.map((c) => (
    `<button class="preset-card" type="button" data-prompt="${escapeHtml(c.prompt)}">
      <span class="preset-card-title">${escapeHtml(c.label)}</span>
      <span class="preset-card-sub">${escapeHtml(c.prompt)}</span>
    </button>`
  )).join('');
  container.querySelectorAll('.preset-card').forEach((card) => {
    card.addEventListener('click', () => {
      $('#query-input').value = card.dataset.prompt;
      runWorkflow(card.dataset.prompt);
    });
  });
}

function applyActiveWorkspaceUI() {
  const ws = getActiveWorkspace();
  if (!ws) return;
  state.activeWorkspaceId = ws.workspace_id;
  localStorage.setItem('antiengine_workspace_id', ws.workspace_id);
  const sub = $('#brand-sub');
  if (sub) sub.textContent = ws.domain === 'retail_demo' ? 'Retail Demo Workspace' : 'Custom Workspace';
  const hint = $('#upload-target-hint');
  if (hint) hint.textContent = ws.domain === 'retail_demo' ? 'select/create a custom workspace first' : `→ ${ws.name}`;
  const reseedBtn = $('#reseed-btn');
  if (reseedBtn) reseedBtn.style.display = ws.domain === 'retail_demo' ? '' : 'none';
  const delWsBtn = $('#delete-ws-btn');
  if (delWsBtn) delWsBtn.classList.toggle('hidden', !!ws.is_builtin || ws.workspace_id === 'retail-demo');
  const input = $('#query-input');
  if (input) {
    input.placeholder = ws.domain === 'retail_demo'
      ? 'Ask about stockouts, reorders, revenue trends, margins, or warehouses…'
      : `Ask anything about ${ws.name} datasets…`;
  }
  renderWorkspaceChips(ws);
}

function closeWorkspaceMenu() {
  $('#ws-menu')?.classList.add('hidden');
  $('#ws-trigger-btn')?.setAttribute('aria-expanded', 'false');
}

function toggleWorkspaceMenu() {
  const menu = $('#ws-menu');
  if (!menu) return;
  const willOpen = menu.classList.contains('hidden');
  menu.classList.toggle('hidden', !willOpen);
  $('#ws-trigger-btn')?.setAttribute('aria-expanded', String(willOpen));
}

function saveSessionToStorage() {
  const wsId = state.activeWorkspaceId || 'retail-demo';
  const key = `antiengine_session_${wsId}`;
  if (state.activeThreadId || state.currentWorkflowId) {
    localStorage.setItem(key, JSON.stringify({
      thread_id: state.activeThreadId,
      workflow_id: state.currentWorkflowId,
      turns: state.activeThreadTurns,
    }));
  } else {
    localStorage.removeItem(key);
  }
}

async function restoreSessionForWorkspace(wsId) {
  try {
    const raw = localStorage.getItem(`antiengine_session_${wsId}`);
    if (!raw) return;
    const saved = JSON.parse(raw);
    if (saved?.workflow_id) {
      await loadSavedWorkflow(saved.workflow_id, { silent: true });
      if (saved.turns != null) {
        state.activeThreadTurns = saved.turns;
        updateThreadBanner();
      }
    } else if (saved?.thread_id) {
      state.activeThreadId = saved.thread_id;
      state.activeThreadTurns = saved.turns || 0;
      updateThreadBanner();
    }
  } catch {
    // Saved workflow may have been deleted; clear stale entry
    localStorage.removeItem(`antiengine_session_${wsId}`);
  }
}

async function loadWorkspaceMemoryUI() {
  const container = $('#ws-memory-pills');
  if (!container) return;
  try {
    const res = await fetchWorkspaceMemory(state.activeWorkspaceId);
    const items = res.items || [];
    if (!items.length) {
      container.innerHTML = '<span class="meta-inline">No persistent workspace notes yet.</span>';
      return;
    }
    container.innerHTML = items.map((m) => `
      <span class="mem-pill">
        <span>${escapeHtml(m.content)}</span>
        <button class="mem-pill-del" type="button" data-mem-id="${escapeHtml(m.memory_id)}" title="Remove memory">✕</button>
      </span>
    `).join('');
    container.querySelectorAll('.mem-pill-del').forEach((btn) => {
      btn.addEventListener('click', async () => {
        await deleteWorkspaceMemory(state.activeWorkspaceId, btn.dataset.memId);
        loadWorkspaceMemoryUI();
        toast('Removed workspace memory note', 'info');
      });
    });
  } catch { /* ignore */ }
}

function selectWorkspace(workspaceId) {
  closeWorkspaceMenu();
  if (workspaceId === state.activeWorkspaceId) return;
  state.activeWorkspaceId = workspaceId;
  state.activeThreadId = null;
  state.activeThreadTurns = 0;
  state.currentWorkflowId = null;
  state.activeDatasetId = null;
  state.dataPage = 0;
  updateThreadBanner();
  renderWorkspaceMenu();
  applyActiveWorkspaceUI();
  refreshHistoryCount();
  restoreSessionForWorkspace(workspaceId);
  if ($('#view-history').classList.contains('active')) loadHistory();
  if ($('#view-data').classList.contains('active')) loadDataTab();
  toast(`Switched to workspace: ${getActiveWorkspace()?.name || state.activeWorkspaceId}`, 'info');
}

function renderWorkspaceMenu() {
  const menu = $('#ws-menu');
  const label = $('#ws-trigger-label');
  const dot = $('#ws-trigger-dot');
  const activeWs = getActiveWorkspace();
  if (label && activeWs) label.textContent = activeWs.name;
  if (dot && activeWs) dot.classList.toggle('demo', activeWs.domain === 'retail_demo');
  if (!menu) return;

  const itemsHtml = state.workspaces.map((w) => {
    const isActive = w.workspace_id === state.activeWorkspaceId;
    const isDemo = w.domain === 'retail_demo';
    const dsCount = (w.datasets || []).length;
    const meta = isDemo
      ? 'Built-in Demo · INR'
      : `${dsCount} dataset${dsCount === 1 ? '' : 's'} · ${w.currency_code || 'USD'}`;
    return `
      <button class="ws-menu-item ${isActive ? 'active' : ''}" type="button" role="option" aria-selected="${isActive}" data-ws-id="${escapeHtml(w.workspace_id)}">
        <span class="ws-item-left">
          <span class="ws-trigger-dot ${isDemo ? 'demo' : ''}"></span>
          <span class="ws-item-copy">
            <span class="ws-item-name">${escapeHtml(w.name)}</span>
            <span class="ws-item-meta">${escapeHtml(meta)}</span>
          </span>
        </span>
        ${isActive ? '<span class="ws-item-check">✓</span>' : ''}
      </button>
    `;
  }).join('');

  menu.innerHTML = `
    <div class="ws-menu-section">Workspaces</div>
    ${itemsHtml}
    <div class="ws-menu-divider"></div>
    <button class="ws-menu-add" type="button" id="ws-menu-add-btn">
      <span>+</span>
      <span>Add Workspace</span>
    </button>
  `;

  menu.querySelectorAll('.ws-menu-item').forEach((btn) => {
    btn.addEventListener('click', () => selectWorkspace(btn.dataset.wsId));
  });
  $('#ws-menu-add-btn')?.addEventListener('click', () => {
    closeWorkspaceMenu();
    switchView('data');
    setTimeout(() => $('#new-ws-name')?.focus(), 50);
  });
}

async function loadWorkspaces(preferredId = null) {
  try {
    const res = await fetchWorkspaces();
    state.workspaces = res.items || [];
    const targetId = preferredId || state.activeWorkspaceId;
    if (!state.workspaces.some((w) => w.workspace_id === targetId)) {
      state.activeWorkspaceId = res.default_workspace_id || 'retail-demo';
    } else {
      state.activeWorkspaceId = targetId;
    }
    renderWorkspaceMenu();
    applyActiveWorkspaceUI();
  } catch { /* ignore */ }
}

async function runWorkflow(queryText) {
  const query = (queryText ?? $('#query-input').value).trim();
  if (!query || state.isRunning) return;

  state.isRunning = true;
  state.events = [];
  state.checkpoints = [];
  state.lastQuery = query;
  $('#query-input').value = '';
  $('#run-btn').disabled = true;
  $('#run-btn').querySelector('span').textContent = 'Running…';
  $('#trace-list').innerHTML = '';
  $('#trace-count').textContent = '0 events';
  $('#ckpt-count').textContent = '0';
  $('#node-inspector').classList.add('hidden');
  setRunBadge('running', 'Orchestrating…');
  dag.reset();
  dag.setNodeState('input', { status: 'running' });
  switchSubtab('response');

  try {
    await streamWorkflow({
      query,
      threadId: state.activeThreadId,
      workspaceId: state.activeWorkspaceId,
      onEvent: handleStreamEvent,
    });
  } catch (err) {
    setRunBadge('failed', 'Error');
    toast(err.message || 'Streaming error', 'err');
  } finally {
    state.isRunning = false;
    $('#run-btn').disabled = false;
    $('#run-btn').querySelector('span').textContent = 'Run';
  }
}

async function loadStatus() {
  try {
    const h = await fetchHealth();
    const dbPill = $('#db-status-pill');
    const dbText = $('#db-status-text');
    if (h.db.mode === 'mongodb' && h.db.connected) {
      dbPill.className = 'status-pill ok';
      dbText.textContent = `MongoDB · ${h.db.database}`;
    } else if (h.db.mode === 'mongomock') {
      dbPill.className = 'status-pill warn';
      dbText.textContent = 'MongoDB (in-memory mock)';
      dbPill.title = 'Live mongod unreachable — running in-memory mongomock fallback. Start MongoDB for disk persistence.';
    } else {
      dbPill.className = 'status-pill err';
      dbText.textContent = 'DB Disconnected';
    }

    const llmPill = $('#llm-status-pill');
    llmPill.className = h.llm.provider === 'local' ? 'status-pill warn' : 'status-pill ok';
    $('#llm-status-text').textContent = `LLM: ${h.llm.label}`;
  } catch {
    $('#db-status-pill').className = 'status-pill err';
    $('#db-status-text').textContent = 'API Offline';
  }
}

async function refreshHistoryCount() {
  try {
    const res = await fetchWorkflows(100, state.activeWorkspaceId);
    $('#history-count').textContent = String(res.count);
  } catch { /* ignore */ }
}

async function loadHistory() {
  const container = $('#history-container');
  try {
    const res = await fetchWorkflows(100, state.activeWorkspaceId);
    $('#history-count').textContent = String(res.count);
    container.innerHTML = renderHistoryTable(res.items || []);

    container.querySelectorAll('button[data-action="open"]').forEach((b) => {
      b.addEventListener('click', () => loadSavedWorkflow(b.dataset.wf));
    });
    container.querySelectorAll('button[data-action="continue"]').forEach((b) => {
      b.addEventListener('click', () => {
        state.activeThreadId = b.dataset.thread;
        state.activeThreadTurns = 1;
        updateThreadBanner();
        switchView('orchestrator');
        $('#query-input').focus();
        toast(`Attached to thread ${state.activeThreadId}`, 'info');
      });
    });
    container.querySelectorAll('button[data-action="delete"]').forEach((b) => {
      b.addEventListener('click', async () => {
        await deleteWorkflow(b.dataset.wf);
        toast(`Deleted ${b.dataset.wf} from MongoDB`, 'ok');
        loadHistory();
      });
    });
  } catch (err) {
    toast(err.message, 'err');
  }
}

async function loadSavedWorkflow(workflowId, { silent = false } = {}) {
  try {
    const detail = await fetchWorkflowDetail(workflowId);
    state.currentWorkflowId = detail.workflow_id;
    state.activeThreadId = detail.thread_id;
    state.sharedState = detail.state_snapshot || {};
    state.checkpoints = detail.checkpoints || [];
    state.events = detail.events || [];
    state.activeThreadTurns = Math.max(1, (state.sharedState.prior_memory || []).length + 1);

    $('#trace-list').innerHTML = '';
    for (const ev of state.events) appendTraceEvent(ev);

    dag.reset();
    dag.setNodeState('input', { status: 'completed' });
    const mappedActive = new Set((detail.active_agents || []).map(mapDagNodeId));
    for (const n of mappedActive) {
      const tr = (state.sharedState.trace || []).find((t) => mapDagNodeId(t.node) === n);
      dag.setNodeState(n, { status: 'completed', duration_ms: tr?.duration_ms ?? null });
    }
    for (const n of detail.skipped_agents || []) {
      const mapped = mapDagNodeId(n);
      if (!mappedActive.has(mapped)) dag.setNodeState(mapped, { status: 'skipped' });
    }
    const toolCounts = {};
    for (const tc of state.sharedState.tool_calls || []) {
      const key = mapDagNodeId(tc.agent);
      toolCounts[key] = (toolCounts[key] || 0) + 1;
    }
    for (const [k, v] of Object.entries(toolCounts)) dag.setNodeState(k, { tool_count: v });

    setRunBadge(detail.status || 'completed', detail.status || 'Loaded');
    $('#workflow-meta-inline').textContent =
      `Loaded ${detail.workflow_id} · ${Math.round(detail.duration_ms || 0)}ms · ${state.checkpoints.length} ckpts`;
    saveSessionToStorage();
    updateThreadBanner();
    renderAllSubtabs();
    if (!silent) {
      switchView('orchestrator');
      switchSubtab('response');
      toast(`Loaded persisted workflow ${workflowId}`, 'ok');
    }
  } catch (err) {
    if (!silent) toast(err.message, 'err');
    else throw err;
  }
}

async function loadDataTab() {
  loadWorkspaceMemoryUI();
  const ws = getActiveWorkspace();
  const tabsEl = $('#collection-tabs');
  if (ws && ws.domain === 'custom_dataset') {
    const datasets = ws.datasets || [];
    $('#data-view-title').textContent = `${ws.name} — Custom Datasets`;
    $('#data-view-sub').textContent = 'Uploaded CSV/JSON datasets with automatic schema inference.';
    $('#data-kpi-strip').innerHTML = `
      <div class="kpi-card tone-indigo"><div class="kpi-label">Datasets</div><div class="kpi-value">${datasets.length}</div><div class="kpi-sub">Uploaded to workspace</div></div>
      <div class="kpi-card tone-blue"><div class="kpi-label">Total Rows</div><div class="kpi-value">${datasets.reduce((a, d) => a + (d.row_count || 0), 0).toLocaleString('en-US')}</div><div class="kpi-sub">Queryable by generic agents</div></div>
      <div class="kpi-card tone-green"><div class="kpi-label">Currency</div><div class="kpi-value">${escapeHtml(ws.currency_symbol || '$')} ${escapeHtml(ws.currency_code || 'USD')}</div><div class="kpi-sub">Configured for workspace</div></div>
    `;
    if (!datasets.length) {
      tabsEl.innerHTML = '';
      $('#data-table-container').innerHTML = '<div class="empty-state compact"><h3>No datasets uploaded yet</h3><p>Click <strong>↑ Upload CSV / JSON</strong> above to add your data and start asking questions.</p></div>';
      $('#data-pagination').innerHTML = '';
      return;
    }
    if (!state.activeDatasetId || !datasets.some((d) => d.dataset_id === state.activeDatasetId)) {
      state.activeDatasetId = datasets[datasets.length - 1].dataset_id;
    }
    tabsEl.innerHTML = datasets.map((d) => (
      `<button class="filter-pill ${d.dataset_id === state.activeDatasetId ? 'active' : ''}" data-ds="${escapeHtml(d.dataset_id)}">${escapeHtml(d.name)} (${d.row_count})</button>`
    )).join('');
    tabsEl.querySelectorAll('.filter-pill').forEach((pill) => {
      pill.addEventListener('click', () => {
        state.activeDatasetId = pill.dataset.ds;
        state.dataPage = 0;
        loadDataTab();
      });
    });
    const res = await fetchDatasetRows(ws.workspace_id, state.activeDatasetId, {
      search: state.dataSearch,
      limit: state.dataLimit,
      skip: state.dataPage * state.dataLimit,
    });
    $('#data-table-container').innerHTML = renderCollectionTable('custom', res.items || []);
    const totalPages = Math.max(1, Math.ceil((res.total || 0) / state.dataLimit));
    $('#data-pagination').innerHTML = `
      <span>Showing ${(res.items || []).length} of ${res.total || 0} row(s)</span>
      <div style="display:flex;gap:6px;align-items:center">
        <button class="btn btn-ghost btn-sm" id="prev-page-btn" ${state.dataPage === 0 ? 'disabled' : ''}>Prev</button>
        <span>Page ${state.dataPage + 1} / ${totalPages}</span>
        <button class="btn btn-ghost btn-sm" id="next-page-btn" ${state.dataPage + 1 >= totalPages ? 'disabled' : ''}>Next</button>
      </div>
    `;
    $('#prev-page-btn')?.addEventListener('click', () => { state.dataPage = Math.max(0, state.dataPage - 1); loadDataTab(); });
    $('#next-page-btn')?.addEventListener('click', () => { state.dataPage += 1; loadDataTab(); });
    return;
  }

  $('#data-view-title').textContent = 'NovaGrid Retail India (Demo) — Data Explorer';
  $('#data-view-sub').textContent = 'Built-in demo collections. Create a custom workspace above to upload your own CSV or JSON.';
  const demoCols = ['inventory', 'sales_transactions', 'suppliers', 'warehouses'];
  tabsEl.innerHTML = demoCols.map((c) => (
    `<button class="filter-pill ${state.dataCollection === c ? 'active' : ''}" data-col="${c}">${c}</button>`
  )).join('');
  tabsEl.querySelectorAll('.filter-pill').forEach((pill) => {
    pill.addEventListener('click', () => {
      state.dataCollection = pill.dataset.col;
      state.dataPage = 0;
      loadDataTab();
    });
  });

  try {
    const ov = await fetchDataOverview();
    $('#data-kpi-strip').innerHTML = `
      <div class="kpi-card tone-blue"><div class="kpi-label">6-Month Revenue</div><div class="kpi-value">₹${Math.round(ov.total_6m_revenue_usd).toLocaleString('en-IN')}</div><div class="kpi-sub">${ov.sales_transaction_count.toLocaleString('en-IN')} sales transactions</div></div>
      <div class="kpi-card tone-indigo"><div class="kpi-label">Inventory Value</div><div class="kpi-value">₹${Math.round(ov.total_inventory_value_usd).toLocaleString('en-IN')}</div><div class="kpi-sub">${ov.total_on_hand_units.toLocaleString('en-IN')} units across ${ov.sku_count} SKUs</div></div>
      <div class="kpi-card tone-red"><div class="kpi-label">Low Stock Alerts</div><div class="kpi-value">${ov.low_stock_count}</div><div class="kpi-sub">SKUs at or below reorder point</div></div>
      <div class="kpi-card tone-green"><div class="kpi-label">Network</div><div class="kpi-value">${ov.warehouse_count} / ${ov.supplier_count}</div><div class="kpi-sub">Warehouses / Suppliers</div></div>
    `;
  } catch { /* ignore */ }
  await loadCollectionPage();
}

async function loadCollectionPage() {
  const col = state.dataCollection;
  const res = await fetchCollection(col, {
    search: state.dataSearch,
    limit: state.dataLimit,
    skip: state.dataPage * state.dataLimit,
  });
  $('#data-table-container').innerHTML = renderCollectionTable(col, res.items || []);
  const totalPages = Math.max(1, Math.ceil((res.total || 0) / state.dataLimit));
  $('#data-pagination').innerHTML = `
    <span>Showing ${(res.items || []).length} of ${res.total || 0} document(s) in <code>${col}</code></span>
    <div style="display:flex;gap:6px;align-items:center">
      <button class="btn btn-ghost btn-sm" id="prev-page-btn" ${state.dataPage === 0 ? 'disabled' : ''}>Prev</button>
      <span>Page ${state.dataPage + 1} / ${totalPages}</span>
      <button class="btn btn-ghost btn-sm" id="next-page-btn" ${state.dataPage + 1 >= totalPages ? 'disabled' : ''}>Next</button>
    </div>
  `;
  $('#prev-page-btn')?.addEventListener('click', () => { state.dataPage = Math.max(0, state.dataPage - 1); loadCollectionPage(); });
  $('#next-page-btn')?.addEventListener('click', () => { state.dataPage += 1; loadCollectionPage(); });
}

function toggleTheme() {
  const current = document.documentElement.getAttribute('data-theme') || 'light';
  const next = current === 'light' ? 'dark' : 'light';
  document.documentElement.setAttribute('data-theme', next);
  localStorage.setItem('antiengine_theme', next);
}

function bindEvents() {
  $('#theme-toggle-btn')?.addEventListener('click', toggleTheme);
  $('#toggle-rail-btn')?.addEventListener('click', toggleRail);
  $('#collapse-rail-btn')?.addEventListener('click', () => setRailCollapsed(true));
  $('#ws-trigger-btn')?.addEventListener('click', (e) => {
    e.stopPropagation();
    toggleWorkspaceMenu();
  });
  document.addEventListener('click', (e) => {
    if (!e.target.closest?.('#ws-dropdown')) closeWorkspaceMenu();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closeWorkspaceMenu();
  });

  $('#ws-create-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const name = $('#new-ws-name').value.trim();
    const [currency_symbol, currency_code, locale] = ($('#new-ws-currency').value || '₹|INR|en-IN').split('|');
    if (!name) return;
    try {
      const ws = await createWorkspace({ name, currency_symbol, currency_code, locale });
      $('#new-ws-name').value = '';
      await loadWorkspaces(ws.workspace_id);
      state.activeDatasetId = null;
      await loadDataTab();
      toast(`Created workspace '${ws.name}'`, 'ok');
    } catch (err) {
      toast(err.message, 'err');
    }
  });

  $('#delete-ws-btn')?.addEventListener('click', async () => {
    const ws = getActiveWorkspace();
    if (!ws || ws.is_builtin || ws.workspace_id === 'retail-demo') return;
    if (!confirm(`Delete workspace "${ws.name}" and all of its uploaded datasets & history?`)) return;
    try {
      await deleteWorkspace(ws.workspace_id);
      state.activeWorkspaceId = 'retail-demo';
      state.activeThreadId = null;
      state.activeThreadTurns = 0;
      state.activeDatasetId = null;
      state.dataPage = 0;
      await loadWorkspaces('retail-demo');
      updateThreadBanner();
      refreshHistoryCount();
      if ($('#view-history').classList.contains('active')) loadHistory();
      await loadDataTab();
      toast(`Deleted workspace '${ws.name}'`, 'ok');
    } catch (err) {
      toast(err.message, 'err');
    }
  });

  $('#upload-dataset-btn')?.addEventListener('click', () => {
    const ws = getActiveWorkspace();
    if (!ws || ws.domain === 'retail_demo') {
      toast('Create or select a custom workspace first, then upload your CSV/JSON file.', 'info');
      $('#new-ws-name')?.focus();
      return;
    }
    $('#dataset-file-input')?.click();
  });

  $('#dataset-file-input')?.addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const res = await uploadDataset(state.activeWorkspaceId, file);
      e.target.value = '';
      await loadWorkspaces(state.activeWorkspaceId);
      state.activeDatasetId = res.dataset?.dataset_id || null;
      state.dataPage = 0;
      await loadDataTab();
      toast(`Uploaded '${res.dataset.name}' (${res.dataset.row_count} rows) — ready to query!`, 'ok');
    } catch (err) {
      toast(err.message, 'err');
    }
  });

  $$('.nav-tab').forEach((btn) => btn.addEventListener('click', () => switchView(btn.dataset.view)));
  $$('.panel-tab').forEach((btn) => btn.addEventListener('click', () => switchSubtab(btn.dataset.subtab)));

  $('#run-btn').addEventListener('click', () => runWorkflow());
  $('#query-input').addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      runWorkflow();
    }
  });

  $$('#preset-chips .chip').forEach((chip) => {
    chip.addEventListener('click', () => {
      $('#query-input').value = chip.dataset.prompt;
      runWorkflow(chip.dataset.prompt);
    });
  });

  $('#ws-memory-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const input = $('#new-mem-input');
    const content = (input?.value || '').trim();
    if (!content) return;
    try {
      await addWorkspaceMemory(state.activeWorkspaceId, content, 'note');
      input.value = '';
      await loadWorkspaceMemoryUI();
      toast('Saved persistent workspace memory', 'ok');
    } catch (err) {
      toast(err.message, 'err');
    }
  });

  $('#new-thread-btn').addEventListener('click', () => {
    state.activeThreadId = null;
    state.activeThreadTurns = 0;
    state.currentWorkflowId = null;
    state.sharedState = {};
    state.checkpoints = [];
    state.events = [];
    saveSessionToStorage();
    updateThreadBanner();
    dag.reset();
    setRunBadge('idle', 'Idle');
    $('#workflow-meta-inline').textContent = '';
    $('#trace-list').innerHTML = '<div class="empty-trace">Fresh thread ready. Enter a query to start.</div>';
    $('#trace-count').textContent = '0 events';
    $('#ckpt-count').textContent = '0';
    $('#query-input').value = '';
    $('#subview-response').innerHTML = `
      <div class="empty-state hero-centered">
        <h3>Ask anything about your workspace data</h3>
        <p>Switch workspaces in the top bar or upload your own CSV/JSON dataset in <strong>Data &amp; Workspaces</strong> to orchestrate agents on any data.</p>
        <div class="preset-grid-2x2" id="preset-chips"></div>
      </div>
    `;
    renderWorkspaceChips(getActiveWorkspace());
    renderSharedStateJson();
    switchView('orchestrator');
    toast('Started a fresh thread', 'info');
  });

  $('#detach-thread-btn').addEventListener('click', () => {
    state.activeThreadId = null;
    state.activeThreadTurns = 0;
    saveSessionToStorage();
    updateThreadBanner();
  });

  $('#close-inspector-btn').addEventListener('click', () => $('#node-inspector').classList.add('hidden'));

  $$('#state-filters .filter-pill').forEach((pill) => {
    pill.addEventListener('click', () => {
      $$('#state-filters .filter-pill').forEach((p) => p.classList.remove('active'));
      pill.classList.add('active');
      state.stateSlice = pill.dataset.slice;
      renderSharedStateJson();
    });
  });

  $('#copy-state-btn').addEventListener('click', async () => {
    await navigator.clipboard.writeText($('#shared-state-json').textContent);
    toast('Copied shared state JSON to clipboard', 'ok');
  });

  $('#refresh-history-btn').addEventListener('click', loadHistory);

  $$('#collection-tabs .filter-pill').forEach((pill) => {
    pill.addEventListener('click', () => {
      $$('#collection-tabs .filter-pill').forEach((p) => p.classList.remove('active'));
      pill.classList.add('active');
      state.dataCollection = pill.dataset.col;
      state.dataPage = 0;
      loadCollectionPage();
    });
  });

  let searchTimer;
  $('#data-search-input').addEventListener('input', (e) => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      state.dataSearch = e.target.value;
      state.dataPage = 0;
      loadCollectionPage();
    }, 240);
  });

  $('#reseed-btn').addEventListener('click', async () => {
    const res = await reseedDatabase();
    toast(`Re-seeded ${res.summary.sales_transactions} sales & ${res.summary.inventory} SKUs`, 'ok');
    loadDataTab();
  });
}

async function init() {
  dag = new WorkflowDAG($('#dag-container'), inspectNode);
  const savedRail = localStorage.getItem('antiengine_rail_collapsed');
  // Default to collapsed for a cleaner workspace unless the user previously expanded it
  setRailCollapsed(savedRail !== '0');
  bindEvents();
  await loadWorkspaces();
  await restoreSessionForWorkspace(state.activeWorkspaceId);
  loadStatus();
  refreshHistoryCount();
}

init();
