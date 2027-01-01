/**
 * API & SSE streaming client for AntiEngine.
 */

export async function fetchHealth() {
  const res = await fetch('/api/health');
  if (!res.ok) throw new Error(`Health check failed (${res.status})`);
  return res.json();
}

export async function fetchWorkflows(limit = 50, workspaceId = null) {
  const qs = new URLSearchParams({ limit: String(limit) });
  if (workspaceId) qs.set('workspace_id', workspaceId);
  const res = await fetch(`/api/workflows?${qs.toString()}`);
  if (!res.ok) throw new Error('Failed to load workflow history');
  return res.json();
}

export async function fetchWorkspaces() {
  const res = await fetch('/api/workspaces');
  if (!res.ok) throw new Error('Failed to load workspaces');
  return res.json();
}

export async function createWorkspace(payload) {
  const res = await fetch('/api/workspaces', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to create workspace');
  }
  return res.json();
}

export async function deleteWorkspace(workspaceId) {
  const res = await fetch(`/api/workspaces/${encodeURIComponent(workspaceId)}`, { method: 'DELETE' });
  if (!res.ok) throw new Error('Failed to delete workspace');
  return res.json();
}

export async function uploadDataset(workspaceId, file, name = '') {
  const form = new FormData();
  form.append('file', file);
  if (name) form.append('name', name);
  const res = await fetch(`/api/workspaces/${encodeURIComponent(workspaceId)}/datasets/upload`, {
    method: 'POST',
    body: form,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to upload dataset');
  }
  return res.json();
}

export async function fetchDatasetRows(workspaceId, datasetId, { search = '', limit = 25, skip = 0 } = {}) {
  const qs = new URLSearchParams({ search, limit: String(limit), skip: String(skip) });
  const res = await fetch(`/api/workspaces/${encodeURIComponent(workspaceId)}/datasets/${encodeURIComponent(datasetId)}/rows?${qs.toString()}`);
  if (!res.ok) throw new Error('Failed to load dataset rows');
  return res.json();
}

export async function deleteDataset(workspaceId, datasetId) {
  const res = await fetch(`/api/workspaces/${encodeURIComponent(workspaceId)}/datasets/${encodeURIComponent(datasetId)}`, {
    method: 'DELETE',
  });
  if (!res.ok) throw new Error('Failed to delete dataset');
  return res.json();
}

export async function fetchRegistry() {
  const res = await fetch('/api/registry');
  if (!res.ok) throw new Error('Failed to load registry');
  return res.json();
}

export async function fetchWorkspaceMemory(workspaceId) {
  const res = await fetch(`/api/workspaces/${encodeURIComponent(workspaceId)}/memory`);
  if (!res.ok) throw new Error('Failed to load workspace memory');
  return res.json();
}

export async function addWorkspaceMemory(workspaceId, content, category = 'note') {
  const res = await fetch(`/api/workspaces/${encodeURIComponent(workspaceId)}/memory`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ content, category }),
  });
  if (!res.ok) throw new Error('Failed to save memory note');
  return res.json();
}

export async function deleteWorkspaceMemory(workspaceId, memoryId) {
  const res = await fetch(`/api/workspaces/${encodeURIComponent(workspaceId)}/memory/${encodeURIComponent(memoryId)}`, {
    method: 'DELETE',
  });
  if (!res.ok) throw new Error('Failed to delete memory note');
  return res.json();
}

export async function fetchWorkflowDetail(workflowId) {
  const res = await fetch(`/api/workflows/${encodeURIComponent(workflowId)}`);
  if (!res.ok) throw new Error(`Workflow ${workflowId} not found`);
  return res.json();
}

export async function deleteWorkflow(workflowId) {
  const res = await fetch(`/api/workflows/${encodeURIComponent(workflowId)}`, { method: 'DELETE' });
  if (!res.ok) throw new Error('Failed to delete workflow');
  return res.json();
}

export async function fetchDataOverview() {
  const res = await fetch('/api/data/overview/stats');
  if (!res.ok) throw new Error('Failed to load data overview');
  return res.json();
}

export async function fetchCollection(collection, { search = '', limit = 40, skip = 0 } = {}) {
  const qs = new URLSearchParams({ search, limit: String(limit), skip: String(skip) });
  const res = await fetch(`/api/data/${encodeURIComponent(collection)}?${qs.toString()}`);
  if (!res.ok) throw new Error(`Failed to fetch ${collection}`);
  return res.json();
}

export async function reseedDatabase() {
  const res = await fetch('/api/seed', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ force: true }),
  });
  if (!res.ok) throw new Error('Failed to re-seed database');
  return res.json();
}

/**
 * Stream a LangGraph workflow over Server-Sent Events using fetch POST.
 */
export async function streamWorkflow({ query, threadId = null, workspaceId = 'retail-demo', onEvent }) {
  const res = await fetch('/api/workflows/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query, thread_id: threadId, workspace_id: workspaceId }),
  });
  if (!res.ok || !res.body) {
    throw new Error(`Stream request failed (${res.status})`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const parts = buffer.split('\n\n');
    buffer = parts.pop() || '';

    for (const chunk of parts) {
      if (!chunk || chunk.startsWith(':')) continue;
      let eventType = 'message';
      const dataLines = [];
      for (const line of chunk.split('\n')) {
        if (line.startsWith('event:')) {
          eventType = line.slice(6).trim();
        } else if (line.startsWith('data:')) {
          dataLines.push(line.slice(5).trim());
        }
      }
      if (dataLines.length > 0) {
        try {
          const parsed = JSON.parse(dataLines.join('\n'));
          if (onEvent) onEvent(eventType, parsed);
        } catch (err) {
          console.warn('SSE parse error:', err);
        }
      }
    }
  }
}
