/**
 * Shared API client and live rate-limit HUD controller.
 */

async function _readResponsePayload(res) {
  const rawText = await res.text();
  if (!rawText) {
    return { data: null, rawText: '' };
  }
  try {
    return { data: JSON.parse(rawText), rawText };
  } catch {
    return { data: null, rawText };
  }
}

function _formatValidationDetail(detailList) {
  const parts = detailList
    .map((item) => {
      if (typeof item === 'string') return item.trim();
      if (!item || typeof item !== 'object') return '';
      const msg = typeof item.msg === 'string' ? item.msg.trim() : '';
      const loc = Array.isArray(item.loc)
        ? item.loc.filter((seg) => seg !== 'body').join('.')
        : '';
      if (loc && msg) return `${loc}: ${msg}`;
      return msg || loc;
    })
    .filter(Boolean);
  return parts.join('; ');
}

function _extractErrorMessage(data, rawText, fallback) {
  if (data && typeof data === 'object') {
    const detail = data.detail;
    if (typeof detail === 'string' && detail.trim()) {
      return detail.trim();
    }
    if (Array.isArray(detail)) {
      const formatted = _formatValidationDetail(detail);
      if (formatted) return formatted;
    }
    if (detail && typeof detail === 'object' && typeof detail.message === 'string' && detail.message.trim()) {
      return detail.message.trim();
    }
    if (Array.isArray(data.errors) && data.errors.length > 0) {
      const formattedErrors = data.errors
        .map((item) => {
          if (typeof item === 'string') return item.trim();
          if (!item || typeof item !== 'object') return '';
          const name = item.filename ? `${item.filename}: ` : '';
          const reason = item.error || item.message || 'Upload failed';
          return `${name}${reason}`;
        })
        .filter(Boolean)
        .join('; ');
      if (formattedErrors) return formattedErrors;
    }
    if (typeof data.message === 'string' && data.message.trim()) {
      return data.message.trim();
    }
  }
  if (rawText && rawText.trim()) {
    return rawText.trim().slice(0, 300);
  }
  return fallback;
}

const Api = {
  async getQuota() {
    const res = await fetch('/api/quota');
    const { data, rawText } = await _readResponsePayload(res);
    if (!res.ok) {
      throw new Error(_extractErrorMessage(data, rawText, 'Failed to fetch quota'));
    }
    return data;
  },

  async listDocuments(mode) {
    const res = await fetch(`/api/documents/${encodeURIComponent(mode)}`);
    const { data, rawText } = await _readResponsePayload(res);
    if (!res.ok) {
      throw new Error(_extractErrorMessage(data, rawText, 'Failed to load documents'));
    }
    return data;
  },

  async uploadDocuments(mode, files) {
    const formData = new FormData();
    for (const file of files) {
      formData.append('files', file);
    }
    const res = await fetch(`/api/documents/${encodeURIComponent(mode)}/upload`, {
      method: 'POST',
      body: formData,
    });
    const { data, rawText } = await _readResponsePayload(res);
    if (!res.ok) {
      throw new Error(_extractErrorMessage(data, rawText, 'Upload failed'));
    }
    return data || { uploaded: [], errors: [], total_uploaded: 0 };
  },

  async deleteDocument(mode, docId) {
    const res = await fetch(
      `/api/documents/${encodeURIComponent(mode)}/${encodeURIComponent(docId)}`,
      { method: 'DELETE' }
    );
    const { data, rawText } = await _readResponsePayload(res);
    if (!res.ok) {
      throw new Error(_extractErrorMessage(data, rawText, 'Failed to delete document'));
    }
    return data;
  },

  async clearDocuments(mode) {
    const res = await fetch(`/api/documents/${encodeURIComponent(mode)}`, {
      method: 'DELETE',
    });
    const { data, rawText } = await _readResponsePayload(res);
    if (!res.ok) {
      throw new Error(_extractErrorMessage(data, rawText, 'Failed to clear documents'));
    }
    return data;
  },

  async askStudy(question) {
    return this._postQuery('/api/study/ask', { question });
  },

  async askKnowledge(question) {
    return this._postQuery('/api/knowledge/ask', { question });
  },

  async rankResumes(query, skills, topN) {
    return this._postQuery('/api/resumes/rank', {
      query,
      skills,
      top_n: topN,
    });
  },

  async _postQuery(url, body) {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const { data, rawText } = await _readResponsePayload(res);
    if (!res.ok) {
      const detail = data && typeof data === 'object' ? data.detail : null;
      const message = _extractErrorMessage(
        data,
        rawText,
        `Request failed (HTTP ${res.status})`
      );
      const err = new Error(message || `Request failed (HTTP ${res.status})`);
      err.status = res.status;
      err.quota =
        detail && typeof detail === 'object' && !Array.isArray(detail) && detail.quota
          ? detail.quota
          : null;
      throw err;
    }
    return data;
  },
};

function formatCountdown(seconds) {
  const safe = Math.max(0, Math.floor(Number(seconds) || 0));
  const mins = String(Math.floor(safe / 60)).padStart(2, '0');
  const secs = String(safe % 60).padStart(2, '0');
  return `${mins}:${secs}`;
}

class QuotaHUD {
  constructor(pillEl, textEl, onStateChange = null) {
    this.pillEl = pillEl;
    this.textEl = textEl;
    this.onStateChange = onStateChange;
    this.timer = null;
    this.resetSeconds = 0;
    this.lastQuota = null;
  }

  update(quota) {
    if (!quota) return;
    this.lastQuota = quota;
    clearInterval(this.timer);
    this.pillEl.classList.remove('low', 'exhausted');

    if (quota.remaining === 0) {
      this.pillEl.classList.add('exhausted');
      this.resetSeconds = Math.max(1, Number(quota.reset_in_seconds) || 1);
      this._renderCountdown(quota.limit);
      this.timer = setInterval(() => {
        this.resetSeconds -= 1;
        if (this.resetSeconds <= 0) {
          clearInterval(this.timer);
          this.refresh();
        } else {
          this._renderCountdown(quota.limit);
        }
      }, 1000);
    } else {
      if (quota.remaining <= 2) this.pillEl.classList.add('low');
      this.textEl.textContent = `${quota.remaining} / ${quota.limit} Queries Left`;
    }

    if (this.onStateChange) this.onStateChange(quota);
  }

  _renderCountdown(limit) {
    this.textEl.textContent = `0 / ${limit} • Resets in ${formatCountdown(this.resetSeconds)}`;
  }

  async refresh() {
    try {
      const data = await Api.getQuota();
      this.update(data.quota);
      return data.quota;
    } catch {
      this.textEl.textContent = 'Quota offline';
      return null;
    }
  }
}
