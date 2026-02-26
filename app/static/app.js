const byId = (id) => document.getElementById(id);

async function refreshPages() {
  const holder = byId('pagesList');
  if (!holder) return;
  const res = await fetch('/api/pages');
  if (!res.ok) return;
  const pages = await res.json();
  holder.innerHTML = pages.map(p => `
    <article class="page-card">
      <div class="muted">#${p.id} · ${p.source_name} · conf ${Math.round((p.confidence||0)*100)}%</div>
      <img class="thumb" src="${p.image_url}" alt="page ${p.id}" />
      <p>${(p.text || '').slice(0, 320)}</p>
    </article>
  `).join('');
}

byId('uploadForm')?.addEventListener('submit', async (e) => {
  e.preventDefault();
  const fd = new FormData(e.target);
  const res = await fetch('/api/upload', { method: 'POST', body: fd });
  const out = await res.json();
  alert(res.ok ? `OCR complete (confidence ${Math.round(out.confidence * 100)}%)` : `Upload failed`);
  refreshPages();
});

byId('photosForm')?.addEventListener('submit', async (e) => {
  e.preventDefault();
  const fd = new FormData(e.target);
  const res = await fetch('/api/google-photos/import', { method: 'POST', body: fd });
  const out = await res.json();
  alert(out.message || 'Queued');
  refreshPages();
});

byId('searchForm')?.addEventListener('submit', async (e) => {
  e.preventDefault();
  const q = byId('searchInput').value;
  const res = await fetch(`/api/search?q=${encodeURIComponent(q)}`);
  const rows = await res.json();
  byId('searchResults').innerHTML = rows.map(r => `
    <article class="page-card">
      <div><a href="${r.image_url}" target="_blank">Open page image</a> · ${r.source_name}</div>
      <p>${r.snippet}</p>
    </article>
  `).join('') || '<p class="muted">No matches.</p>';
});

async function loadNextReview() {
  const panel = byId('reviewPanel');
  const res = await fetch('/api/review/next');
  if (!res.ok) { panel.innerHTML = '<p>No review items.</p>'; return; }
  const p = await res.json();
  panel.innerHTML = `
    <img src="${p.image_url}" alt="review page" />
    <p class="muted">Recognized text:</p>
    <textarea id="correctionText" rows="5" style="width:100%">${p.recognized_text || ''}</textarea>
    <div style="display:flex; gap:.5rem; margin-top:.4rem; flex-wrap:wrap;">
      <button id="submitType">Save typed correction</button>
      <button id="startVoice">🎤 Speak correction</button>
      <span class="muted">confidence ${Math.round((p.confidence||0)*100)}%</span>
    </div>
  `;

  byId('submitType').onclick = () => submitCorrection(p.page_id, 'type');
  byId('startVoice').onclick = () => startVoice(p.page_id);
}

async function submitCorrection(pageId, mode) {
  const fd = new FormData();
  fd.append('corrected_text', byId('correctionText').value);
  fd.append('mode', mode);
  const res = await fetch(`/api/review/${pageId}/correct`, { method: 'POST', body: fd });
  if (res.ok) {
    alert('Correction learned. Next sample loaded.');
    loadNextReview();
    refreshPages();
  }
}

function startVoice(pageId) {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRecognition) return alert('Speech recognition unsupported on this device/browser.');
  const recog = new SpeechRecognition();
  recog.lang = 'en-US';
  recog.onresult = (evt) => {
    byId('correctionText').value = evt.results[0][0].transcript;
    submitCorrection(pageId, 'voice');
  };
  recog.start();
}

byId('nextReview')?.addEventListener('click', loadNextReview);
byId('refreshPages')?.addEventListener('click', refreshPages);
byId('exportModel')?.addEventListener('click', () => { window.location.href = '/api/model/export'; });

refreshPages();
