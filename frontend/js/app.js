/**
 * Workspace controller for Study Studio, Resume Assistant, and Knowledge Base.
 */

const MODE_CONFIG = {
  study: {
    vaultTitle: 'Study PDFs',
    heading: 'Study Studio',
    subtitle: 'Ask questions grounded strictly in your uploaded study PDFs with page-level citations.',
    queryLabel: 'Question',
    placeholder: 'e.g., Summarize the key theorems in chapter 3 and explain their assumptions...',
    btnText: 'Ask Study Agent',
    dropHint: 'Upload textbooks, lecture notes, or research papers (PDF)',
  },
  resume: {
    vaultTitle: 'Resume Pool',
    heading: 'Resume Assistant',
    subtitle: 'Bulk-upload candidate resumes and rank the top matches by technology stack and experience.',
    queryLabel: 'Role & Screening Criteria',
    placeholder: 'e.g., Select the top resumes with Python, LangGraph, CI/CD pipelines, and Git',
    btnText: 'Rank Top Resumes',
    dropHint: 'Upload single or bulk candidate PDF resumes',
  },
  knowledge: {
    vaultTitle: 'Documentation Vault',
    heading: 'Knowledge Base',
    subtitle: 'Query your uploaded domain documentation and get verified, source-attributed answers.',
    queryLabel: 'Question',
    placeholder: 'e.g., What are the deployment prerequisites and rollback steps in our docs?',
    btnText: 'Query Knowledge Base',
    dropHint: 'Upload technical manuals, SOPs, or domain PDFs',
  },
};

let currentMode = 'study';
let quotaHUD = null;
let docsRequestToken = 0;
let queryRequestToken = 0;

document.addEventListener('DOMContentLoaded', () => {
  const params = new URLSearchParams(window.location.search);
  const initialMode = params.get('mode');
  if (initialMode && MODE_CONFIG[initialMode]) {
    currentMode = initialMode;
  }

  const quotaPill = document.getElementById('quota-pill');
  const quotaText = document.getElementById('quota-text');
  const submitBtn = document.getElementById('submit-btn');

  quotaHUD = new QuotaHUD(quotaPill, quotaText, (quota) => {
    submitBtn.disabled = quota.remaining === 0;
  });
  quotaHUD.refresh();

  setupModeTabs();
  setupUploader();
  setupDocListActions();
  setupQueryForm();
  switchMode(currentMode, { syncUrl: false });
});

function setupModeTabs() {
  document.querySelectorAll('.seg-tab').forEach((tab) => {
    tab.addEventListener('click', () => {
      if (tab.dataset.mode && MODE_CONFIG[tab.dataset.mode]) {
        switchMode(tab.dataset.mode, { syncUrl: true });
      }
    });
  });
}

function switchMode(mode, { syncUrl = true } = {}) {
  const nextMode = MODE_CONFIG[mode] ? mode : 'study';
  currentMode = nextMode;
  queryRequestToken += 1;

  const cfg = MODE_CONFIG[nextMode];

  document.querySelectorAll('.seg-tab').forEach((t) => {
    const isActive = t.dataset.mode === nextMode;
    t.classList.toggle('active', isActive);
    t.setAttribute('aria-selected', String(isActive));
  });

  if (syncUrl && window.history && typeof window.history.replaceState === 'function') {
    const url = new URL(window.location.href);
    url.searchParams.set('mode', nextMode);
    window.history.replaceState(null, '', `${url.pathname}${url.search}${url.hash}`);
  }

  document.getElementById('vault-title').textContent = cfg.vaultTitle;
  document.getElementById('mode-heading').textContent = cfg.heading;
  document.getElementById('mode-subtitle').textContent = cfg.subtitle;
  document.getElementById('query-label').textContent = cfg.queryLabel;
  document.getElementById('query-input').placeholder = cfg.placeholder;
  document.getElementById('submit-btn').textContent = cfg.btnText;
  document.getElementById('dropzone-hint').textContent = cfg.dropHint;

  const resumeControls = document.getElementById('resume-controls');
  resumeControls.hidden = nextMode !== 'resume';

  const submitBtn = document.getElementById('submit-btn');
  submitBtn.disabled = quotaHUD?.lastQuota?.remaining === 0;

  document.getElementById('results-area').innerHTML = '';
  setUploadStatus('');
  loadDocuments(nextMode);
}

function setUploadStatus(message, isError = false) {
  const statusEl = document.getElementById('upload-status');
  if (!statusEl) return;
  statusEl.textContent = message;
  statusEl.classList.toggle('error', Boolean(isError && message));
}

function setupUploader() {
  const dropzone = document.getElementById('dropzone');
  const fileInput = document.getElementById('file-input');
  const clearBtn = document.getElementById('clear-docs-btn');

  dropzone.addEventListener('click', () => fileInput.click());
  dropzone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      fileInput.click();
    }
  });

  fileInput.addEventListener('change', (e) => {
    if (e.target.files.length) handleFiles(e.target.files);
    fileInput.value = '';
  });

  dropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropzone.classList.add('dragover');
  });
  dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
  dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
    if (e.dataTransfer.files.length) handleFiles(e.dataTransfer.files);
  });

  clearBtn.addEventListener('click', async () => {
    if (clearBtn.disabled) return;
    const requestMode = currentMode;
    clearBtn.disabled = true;
    try {
      await Api.clearDocuments(requestMode);
      if (requestMode === currentMode) {
        setUploadStatus('');
        await loadDocuments(requestMode);
      }
    } catch (err) {
      if (requestMode === currentMode) {
        setUploadStatus(err.message || 'Failed to clear documents.', true);
      }
    } finally {
      clearBtn.disabled = false;
    }
  });
}

function setupDocListActions() {
  const listEl = document.getElementById('doc-list');
  listEl.addEventListener('click', async (e) => {
    const deleteBtn = e.target.closest('.doc-delete-btn');
    if (!deleteBtn || deleteBtn.disabled) return;
    const docId = deleteBtn.dataset.docId;
    if (!docId) return;

    const requestMode = currentMode;
    deleteBtn.disabled = true;
    try {
      await Api.deleteDocument(requestMode, docId);
      if (requestMode === currentMode) {
        setUploadStatus('');
        await loadDocuments(requestMode);
      }
    } catch (err) {
      if (requestMode === currentMode) {
        setUploadStatus(err.message || 'Failed to delete document.', true);
      }
    } finally {
      if (deleteBtn.isConnected) {
        deleteBtn.disabled = false;
      }
    }
  });
}

async function handleFiles(fileList) {
  const requestMode = currentMode;
  const files = Array.from(fileList);
  const batchSize = 15;
  let uploadedTotal = 0;
  let errorTotal = 0;
  const batchErrors = [];

  for (let i = 0; i < files.length; i += batchSize) {
    const batch = files.slice(i, i + batchSize);
    if (requestMode === currentMode) {
      setUploadStatus(
        `Indexing ${Math.min(i + batch.length, files.length)} / ${files.length} PDFs...`,
        false
      );
    }
    try {
      const res = await Api.uploadDocuments(requestMode, batch);
      uploadedTotal += res.total_uploaded || 0;
      const errs = res.errors || [];
      errorTotal += errs.length;
      for (const item of errs) {
        if (item && item.filename && item.error) {
          batchErrors.push(`${item.filename}: ${item.error}`);
        }
      }
    } catch (err) {
      if (requestMode === currentMode) {
        setUploadStatus(`Error: ${err.message || 'Upload failed'}`, true);
      }
      return;
    }
  }

  if (requestMode !== currentMode) return;

  if (errorTotal > 0) {
    const detail = batchErrors.length ? ` (${batchErrors.slice(0, 2).join('; ')})` : '';
    setUploadStatus(
      `Indexed ${uploadedTotal} PDF(s), ${errorTotal} failed${detail}.`,
      uploadedTotal === 0
    );
  } else {
    setUploadStatus(`Successfully indexed ${uploadedTotal} PDF(s).`, false);
  }
  loadDocuments(requestMode);
}

async function loadDocuments(targetMode = currentMode) {
  const listEl = document.getElementById('doc-list');
  const countEl = document.getElementById('doc-count');
  docsRequestToken += 1;
  const token = docsRequestToken;
  const requestMode = targetMode;

  try {
    const data = await Api.listDocuments(requestMode);
    if (token !== docsRequestToken || requestMode !== currentMode) return;

    const docs = data.documents || [];
    countEl.textContent = `${docs.length} file${docs.length === 1 ? '' : 's'}`;

    if (!docs.length) {
      listEl.innerHTML = `<div class="hint-text">No PDFs indexed in this mode yet.</div>`;
      return;
    }

    listEl.innerHTML = docs
      .map(
        (d) => `
      <div class="doc-item">
        <div class="doc-meta">
          <div class="doc-name" title="${escapeHtml(d.filename)}">${escapeHtml(d.filename)}</div>
          <div class="doc-sub">${d.page_count} pages • ${d.chunk_count} chunks</div>
        </div>
        <button
          type="button"
          class="btn-icon doc-delete-btn"
          data-doc-id="${escapeHtml(d.id)}"
          title="Remove document"
          aria-label="Remove ${escapeHtml(d.filename)}"
        >&times;</button>
      </div>`
      )
      .join('');
  } catch (err) {
    if (token !== docsRequestToken || requestMode !== currentMode) return;
    listEl.innerHTML = `<div class="error-banner">${escapeHtml(err.message || 'Failed to load documents.')}</div>`;
  }
}

function setupQueryForm() {
  const form = document.getElementById('query-form');
  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const query = document.getElementById('query-input').value.trim();
    const resultsArea = document.getElementById('results-area');
    const submitBtn = document.getElementById('submit-btn');

    if (query.length < 2) {
      resultsArea.innerHTML =
        '<div class="error-banner">Please enter at least 2 characters before running analysis.</div>';
      return;
    }

    const requestMode = currentMode;
    queryRequestToken += 1;
    const token = queryRequestToken;

    let topN = 5;
    let skills = [];
    if (requestMode === 'resume') {
      const rawSkills = document.getElementById('skills-input').value;
      skills = rawSkills
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);
      const topNInput = document.getElementById('top-n-input');
      const parsed = Number.parseInt(topNInput.value, 10);
      topN = Number.isFinite(parsed) ? Math.max(1, Math.min(20, parsed)) : 5;
      topNInput.value = String(topN);
    }

    submitBtn.disabled = true;
    resultsArea.innerHTML = '<div class="status-card">Running retrieval &amp; synthesis...</div>';

    let quotaApplied = false;
    let latestQuota = quotaHUD?.lastQuota || null;

    try {
      let data;
      if (requestMode === 'study') {
        data = await Api.askStudy(query);
      } else if (requestMode === 'knowledge') {
        data = await Api.askKnowledge(query);
      } else {
        data = await Api.rankResumes(query, skills, topN);
      }

      if (data && data.quota) {
        quotaHUD.update(data.quota);
        quotaApplied = true;
        latestQuota = data.quota;
      }

      if (token !== queryRequestToken || requestMode !== currentMode) return;

      if (requestMode === 'resume') {
        renderCandidates(data);
      } else {
        renderTextAnswer(data);
      }
    } catch (err) {
      if (err && err.quota) {
        quotaHUD.update(err.quota);
        quotaApplied = true;
        latestQuota = err.quota;
      }

      if (token !== queryRequestToken || requestMode !== currentMode) return;

      resultsArea.innerHTML = `<div class="error-banner">${escapeHtml(
        err.message || 'Request failed.'
      )}</div>`;
    } finally {
      if (!quotaApplied) {
        const refreshed = await quotaHUD.refresh();
        if (refreshed) {
          latestQuota = refreshed;
        }
      }
      if (token === queryRequestToken) {
        submitBtn.disabled = latestQuota?.remaining === 0;
      }
    }
  });
}

function renderTextAnswer(data) {
  const resultsArea = document.getElementById('results-area');
  const citations = (data.citations || [])
    .map((c) => {
      const rawScore = Number(c.score ?? 0);
      const pct = Number.isFinite(rawScore)
        ? Math.max(0, Math.min(100, Math.round(rawScore * 100)))
        : 0;
      return `
      <div class="citation-card">
        <div class="citation-head">
          <span>${escapeHtml(c.filename)} &bull; Page ${escapeHtml(c.page_num)}</span>
          <span>${pct}%</span>
        </div>
        <div class="citation-excerpt">${escapeHtml(c.excerpt || '')}</div>
      </div>`;
    })
    .join('');

  resultsArea.innerHTML = `
    <div class="answer-card">${escapeHtml(data.answer || '')}</div>
    ${citations ? `<div class="citations-grid">${citations}</div>` : ''}
  `;
}

function renderCandidates(data) {
  const resultsArea = document.getElementById('results-area');
  const candidates = data.candidates || [];
  if (!candidates.length) {
    resultsArea.innerHTML = `<div class="status-card">${escapeHtml(
      data.message || 'No matching resumes found.'
    )}</div>`;
    return;
  }

  const cards = candidates
    .map((c, idx) => {
      const matched = (c.matched_skills || [])
        .map((s) => `<span class="skill-chip matched">&check; ${escapeHtml(s)}</span>`)
        .join('');
      const missing = (c.missing_skills || [])
        .map((s) => `<span class="skill-chip missing">&times; ${escapeHtml(s)}</span>`)
        .join('');
      const parsedScore = Number(c.match_score ?? 0);
      const score = Number.isFinite(parsedScore)
        ? Math.max(0, Math.min(100, Math.round(parsedScore)))
        : 0;
      return `
        <article class="candidate-card">
          <div class="candidate-top">
            <div class="candidate-identity">
              <div class="candidate-rank">Rank #${idx + 1}</div>
              <div class="candidate-name">${escapeHtml(c.filename)}</div>
            </div>
            <div class="match-badge">${score}%</div>
          </div>
          <div class="match-bar-track">
            <div class="match-bar-fill" style="width: ${score}%"></div>
          </div>
          <div class="skill-tags">${matched}${missing}</div>
          <p class="candidate-summary">${escapeHtml(c.summary || '')}</p>
          <div class="candidate-evidence">${escapeHtml(c.evidence || '')}</div>
        </article>`;
    })
    .join('');

  resultsArea.innerHTML = `
    <div class="hint-text">Scanned ${escapeHtml(data.total_resumes_scanned ?? 0)} resumes &bull; Shortlisted ${escapeHtml(data.shortlisted_count ?? candidates.length)} &bull; Showing Top ${candidates.length}</div>
    <div class="candidate-grid">${cards}</div>
  `;
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}
