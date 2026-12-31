/**
 * Vertical interactive SVG DAG visualizer for the right-side Live Workflow rail.
 * Theme-aware via CSS custom properties so it looks crisp in both Light & Dark mode.
 */

const NODES = [
  { id: 'input', label: 'User Input', sub: 'Query & thread memory', x: 96, y: 10, w: 168, h: 42, accent: '#64748b' },
  { id: 'planner', label: 'Planning Agent', sub: 'Decompose into tasks', x: 96, y: 70, w: 168, h: 44, accent: '#6366f1' },
  { id: 'validator', label: 'Plan Validator', sub: '6-gate audit', x: 96, y: 132, w: 168, h: 44, accent: '#8b5cf6' },
  { id: 'sales_research', label: 'Sales Research', sub: 'MongoDB sales tools', x: 14, y: 204, w: 158, h: 48, accent: '#0d9488' },
  { id: 'inventory_research', label: 'Inventory Research', sub: 'MongoDB stock tools', x: 188, y: 204, w: 158, h: 48, accent: '#0284c7' },
  { id: 'analysis', label: 'Analysis Agent', sub: 'Pandas KPI & risk model', x: 96, y: 280, w: 168, h: 44, accent: '#4f46e5' },
  { id: 'decision', label: 'Decision Agent', sub: 'Actions & INR impact', x: 96, y: 342, w: 168, h: 44, accent: '#d97706' },
  { id: 'response', label: 'Response Agent', sub: 'Summary + evidence', x: 96, y: 404, w: 168, h: 44, accent: '#059669' },
];

const EDGES = [
  { from: 'input', to: 'planner', path: 'M 180 52 L 180 70', type: 'solid' },
  { from: 'planner', to: 'validator', path: 'M 180 114 L 180 132', type: 'solid' },
  { from: 'validator', to: 'planner', path: 'M 264 154 C 318 154, 318 92, 264 92', type: 'retry' },
  { from: 'validator', to: 'sales_research', path: 'M 150 176 C 150 190, 93 188, 93 204', type: 'cond' },
  { from: 'validator', to: 'inventory_research', path: 'M 210 176 C 210 190, 267 188, 267 204', type: 'cond' },
  { from: 'sales_research', to: 'analysis', path: 'M 93 252 C 93 268, 150 266, 150 280', type: 'solid' },
  { from: 'inventory_research', to: 'analysis', path: 'M 267 252 C 267 268, 210 266, 210 280', type: 'solid' },
  { from: 'analysis', to: 'decision', path: 'M 180 324 L 180 342', type: 'solid' },
  { from: 'decision', to: 'response', path: 'M 180 386 L 180 404', type: 'solid' },
];

export class WorkflowDAG {
  constructor(container, onNodeClick) {
    this.container = container;
    this.onNodeClick = onNodeClick;
    this.nodeState = {};
    this.reset();
  }

  reset() {
    for (const n of NODES) {
      this.nodeState[n.id] = { status: 'idle', duration_ms: null, tool_count: 0 };
    }
    this.render();
  }

  setNodeState(id, patch) {
    if (!this.nodeState[id]) return;
    this.nodeState[id] = { ...this.nodeState[id], ...patch };
    this.render();
  }

  incrementToolCount(id) {
    if (!this.nodeState[id]) return;
    this.nodeState[id].tool_count = (this.nodeState[id].tool_count || 0) + 1;
    this.render();
  }

  edgeClass(edge) {
    const f = this.nodeState[edge.from]?.status || 'idle';
    const t = this.nodeState[edge.to]?.status || 'idle';
    if (edge.type === 'retry') {
      return t === 'running' && f === 'retrying' ? 'edge-line retry active' : 'edge-line retry';
    }
    if (t === 'skipped' || f === 'skipped') return 'edge-line skipped';
    if (t === 'running') return 'edge-line active';
    if (f === 'completed' && t === 'completed') return 'edge-line done';
    return 'edge-line';
  }

  render() {
    const edgesHtml = EDGES.map((e) => {
      const cls = this.edgeClass(e);
      const isActive = cls.includes('active');
      const marker = isActive ? 'url(#v-arrow-amber)' : cls.includes('done') ? 'url(#v-arrow-green)' : 'url(#v-arrow-dim)';
      const pulse = isActive
        ? `<circle r="3.5" fill="#d97706"><animateMotion dur="0.8s" repeatCount="indefinite" path="${e.path}" /></circle>`
        : '';
      const label = e.type === 'retry'
        ? `<text x="310" y="126" fill="var(--text-dim)" font-size="8.5" font-family="JetBrains Mono, monospace">retry</text>`
        : '';
      return `<path d="${e.path}" class="${cls}" marker-end="${e.type === 'retry' ? '' : marker}" />${pulse}${label}`;
    }).join('');

    const nodesHtml = NODES.map((n) => {
      const st = this.nodeState[n.id] || { status: 'idle', duration_ms: null, tool_count: 0 };
      const strokeColor =
        st.status === 'running' ? '#d97706' :
        st.status === 'completed' ? '#059669' :
        st.status === 'failed' ? '#e11d48' :
        'var(--dag-node-border)';
      const fillColor =
        st.status === 'running' ? 'var(--dag-node-active)' :
        st.status === 'completed' ? 'var(--dag-node-done)' :
        'var(--dag-node-bg)';

      const statusText =
        st.status === 'running' ? 'RUN' :
        st.status === 'skipped' ? 'SKIP' :
        st.status === 'failed' ? 'ERR' :
        st.duration_ms != null ? `${Math.round(st.duration_ms)}ms` :
        st.status === 'completed' ? '✓' : '';

      const statusColor =
        st.status === 'running' ? '#d97706' :
        st.status === 'completed' ? '#059669' :
        st.status === 'failed' ? '#e11d48' :
        'var(--text-dim)';

      const toolPill = st.tool_count > 0
        ? `<g transform="translate(${n.w - 38}, ${n.h - 15})">
             <rect width="32" height="11" rx="5.5" fill="var(--primary-soft)" />
             <text x="16" y="8.2" text-anchor="middle" fill="var(--primary)" font-size="7.5" font-weight="600" font-family="JetBrains Mono, monospace">${st.tool_count}t</text>
           </g>`
        : '';

      return `
        <g class="dag-node ${st.status}" data-node="${n.id}" transform="translate(${n.x}, ${n.y})">
          <rect class="node-ring" x="-3" y="-3" width="${n.w + 6}" height="${n.h + 6}" rx="11" fill="none" stroke="${strokeColor}" stroke-width="1.4" opacity="0" />
          <rect class="node-rect" width="${n.w}" height="${n.h}" rx="8.5" fill="${fillColor}" stroke="${strokeColor}" stroke-width="1.4" />
          <rect x="0" y="6" width="3.5" height="${n.h - 12}" rx="1.75" fill="${st.status === 'skipped' ? 'var(--border-strong)' : n.accent}" />
          <text x="11" y="18" fill="var(--dag-text)" font-size="11" font-weight="600" font-family="Inter, sans-serif">${n.label}</text>
          <text x="11" y="33" fill="var(--dag-sub)" font-size="9" font-family="Inter, sans-serif">${n.sub}</text>
          ${statusText ? `<text x="${n.w - 8}" y="18" text-anchor="end" fill="${statusColor}" font-size="9" font-weight="700" font-family="JetBrains Mono, monospace">${statusText}</text>` : ''}
          ${toolPill}
        </g>
      `;
    }).join('');

    this.container.innerHTML = `
      <svg class="dag-svg" viewBox="0 0 360 458" role="img" aria-label="Vertical LangGraph orchestration workflow">
        <defs>
          <marker id="v-arrow-dim" viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--dag-edge)" />
          </marker>
          <marker id="v-arrow-amber" viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#d97706" />
          </marker>
          <marker id="v-arrow-green" viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#059669" />
          </marker>
        </defs>
        ${edgesHtml}
        ${nodesHtml}
      </svg>
    `;

    this.container.querySelectorAll('.dag-node').forEach((el) => {
      el.addEventListener('click', () => {
        if (this.onNodeClick) this.onNodeClick(el.getAttribute('data-node'));
      });
    });
  }
}
