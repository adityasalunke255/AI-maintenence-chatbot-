(() => {
  const $ = (sel) => document.querySelector(sel);
  const statusEl = $('#status');
  const listEl = $('#list');
  const minConfEl = $('#minConf');
  const limitEl = $('#limit');
  const refreshBtn = $('#refreshBtn');

  async function fetchJSON(url, opts = {}) {
    const res = await fetch(url, {
      headers: { 'Content-Type': 'application/json' },
      ...opts,
    });
    if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
    return await res.json();
  }

  function rowCard(item) {
    const conf = item.confidence ?? 0;
    const gate = item.gate_confidence ?? null;
    const badge = conf >= 0.6 ? 'ok' : 'warn';
    const usedGate = item.used_gate ? '• gate' : '';

    const wrapper = document.createElement('div');
    wrapper.className = 'rowcard';
    wrapper.innerHTML = `
      <div class="grid">
        <div>
          <div><span class="badge ${badge}">conf ${(conf || 0).toFixed(2)}</span> <span class="badge">${item.pred_intent || 'unknown'}</span> <span class="badge muted">${item.ai_model_used || ''} ${usedGate}</span></div>
          <div style="margin-top:6px;">${escapeHtml(item.user_input || '')}</div>
          <div class="muted" style="margin-top:6px; font-size:12px;">${item.timestamp || ''}</div>
        </div>
        <div>
          <div class="muted" style="font-size:12px;">Gate: ${item.gate_intent || '-'} (${gate !== null ? gate.toFixed(2) : '-'}) • Variant: ${item.prompt_variant || '-'} / ${item.model_variant || '-'}</div>
          <form class="label-form">
            <select name="intent" required>
              ${['greeting','report_issue','query_data','query_status','help','system_status','unknown'].map(i => `<option ${i===item.pred_intent?'selected':''}>${i}</option>`).join('')}
            </select>
            <input name="machine_id" placeholder="machine_id" value="${escapeAttr(item.extracted_info?.machine_id || '')}"/>
            <input name="problem_type" placeholder="problem_type" value="${escapeAttr(item.extracted_info?.problem_type || '')}"/>
            <input name="severity" placeholder="severity" value="${escapeAttr(item.extracted_info?.severity || '')}"/>
            <input name="location" placeholder="location" value="${escapeAttr(item.extracted_info?.location || '')}"/>
            <input name="note" placeholder="note (optional)"/>
            <button>Submit</button>
          </form>
        </div>
      </div>
    `;

    const form = wrapper.querySelector('form');
    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      const fd = new FormData(form);
      const payload = Object.fromEntries(fd.entries());
      payload.id = item.id;
      try {
        form.querySelector('button').disabled = true;
        statusEl.textContent = 'Submitting…';
        const r = await fetchJSON('/admin/label', { method: 'POST', body: JSON.stringify(payload) });
        statusEl.textContent = r.ok ? (r.online_updated ? 'Saved and model updated.' : 'Saved.') : 'Error saving label';
        // remove row on success
        if (r.ok) wrapper.remove();
      } catch (err) {
        console.error(err);
        statusEl.textContent = 'Failed to submit label';
      } finally {
        form.querySelector('button').disabled = false;
      }
    });

    return wrapper;
  }

  function escapeHtml(s){
    return (s||'').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;','\'':'&#39;'}[c]));
  }
  function escapeAttr(s){
    return escapeHtml(s).replace(/"/g,'&quot;');
  }

  async function refresh() {
    try {
      statusEl.textContent = 'Loading…';
      listEl.innerHTML = '';
      const minConf = parseFloat(minConfEl.value || '0.6');
      const limit = parseInt(limitEl.value || '100', 10);
      const data = await fetchJSON(`/admin/review_items?min_conf=${encodeURIComponent(minConf)}&limit=${encodeURIComponent(limit)}`);
      if (!data.ok) throw new Error(data.error || 'unknown error');
      if (!data.items.length) {
        statusEl.textContent = 'No items to review.';
        return;
      }
      statusEl.textContent = `Loaded ${data.items.length} items.`;
      const frag = document.createDocumentFragment();
      data.items.forEach(item => frag.appendChild(rowCard(item)));
      listEl.appendChild(frag);
    } catch (err) {
      console.error(err);
      statusEl.textContent = 'Failed to load review items';
    }
  }

  refreshBtn.addEventListener('click', refresh);
  document.addEventListener('DOMContentLoaded', refresh);
})();
