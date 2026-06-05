/* ═══ CyberShield AI - Dashboard JavaScript ═══ */

let socket = null;
let streamRunning = false;
let feedItems = [];
let charts = {};
let systemSettings = { stream_interval: 3 };

// ─── Initialize ────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    // Load persisted settings
    fetch('/api/settings')
        .then(r => r.json())
        .then(data => { systemSettings = data; })
        .catch(() => {});

    initSocket();
    loadStats();
    initCharts();
    setInterval(loadStats, 15000);

    // Sidebar toggle
    const toggle = document.getElementById('menuToggle');
    const sidebar = document.getElementById('sidebar');
    const overlay = document.getElementById('sidebarOverlay');
    if (toggle && sidebar && overlay) {
        toggle.addEventListener('click', () => {
            sidebar.classList.toggle('open');
            overlay.classList.toggle('open');
        });
        overlay.addEventListener('click', () => {
            sidebar.classList.remove('open');
            overlay.classList.remove('open');
        });
    }

    // Enter key for analyze
    const input = document.getElementById('analyzeInput');
    if (input) input.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); analyzeText(); }
    });
});

// ─── WebSocket ─────────────────────────────────────
function initSocket() {
    try {
        socket = io();
        socket.on('connect', () => console.log('[WS] Connected'));
        socket.on('new_detection', handleNewDetection);
        socket.on('analysis_result', handleAnalysisResult);
        socket.on('stream_status', (data) => updateStreamUI(data.running));
    } catch (e) {
        console.log('[WS] Socket.IO not available, using REST API');
    }
}

function handleNewDetection(data) {
    addFeedItem(data);
    updateAlertCount();
    loadStats();

    // Dynamically append new detections to history table if we are on the History page
    const historyBody = document.getElementById('historyBody');
    if (historyBody && data.post) {
        const p = data.post;
        
        // Remove empty row if it exists
        const emptyRow = historyBody.querySelector('.empty-row');
        if (emptyRow) {
            emptyRow.parentElement.remove();
        }

        const tr = document.createElement('tr');
        tr.className = p.prediction === 1 ? 'row-flagged' : '';
        tr.innerHTML = `
            <td style="text-align: center;"><input type="checkbox" class="post-checkbox" value="${p.id}" onclick="updateDeleteButton()"></td>
            <td>#${p.id}</td>
            <td class="text-cell" title="${p.text.replace(/"/g,'&quot;')}">${p.text.substring(0, 60)}${p.text.length > 60 ? '...' : ''}</td>
            <td><span class="source-badge source-${p.source}">${p.source}</span></td>
            <td><span class="pred-badge pred-${p.prediction === 1 ? 'bully' : 'safe'}">${p.prediction_label}</span></td>
            <td>${(p.confidence * 100).toFixed(1)}%</td>
            <td><span class="severity-badge severity-${p.severity}">${p.severity}</span></td>
            <td><span class="status-badge status-${p.moderator_action}">${p.moderator_action}</span></td>
            <td class="action-cell">
                <button class="btn-sm btn-view" onclick="viewDetail(${p.id})">View</button>
                ${p.moderator_action === 'pending' ? `
                    <button class="btn-sm btn-confirm" onclick="moderate(${p.id},'confirmed')">✓</button>
                    <button class="btn-sm btn-reject" onclick="moderate(${p.id},'rejected')">✗</button>
                ` : ''}
            </td>
        `;
        historyBody.insertBefore(tr, historyBody.firstChild);

        // Limit display rows to page size (20)
        if (historyBody.children.length > 20) {
            historyBody.removeChild(historyBody.lastChild);
        }
    }
}

function handleAnalysisResult(data) {
    displayResult(data);
    addFeedItem(data);
}

// ─── Stream Control ────────────────────────────────
function toggleStream() {
    if (streamRunning) {
        if (socket) socket.emit('stop_stream');
        else fetch('/api/stream/stop', { method: 'POST' });
        updateStreamUI(false);
    } else {
        if (socket) socket.emit('start_stream', { interval: 3 });
        else fetch('/api/stream/start', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({interval: 3}) });
        updateStreamUI(true);
    }
}

function updateStreamUI(running) {
    streamRunning = running;
    const btn = document.getElementById('btnStartStream');
    const dot = document.querySelector('.indicator-dot');
    const text = document.querySelector('.indicator-text');
    if (btn) {
        btn.innerHTML = running
            ? '<svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/></svg><span>Stop Stream</span>'
            : '<svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><polygon points="5 3 19 12 5 21 5 3"/></svg><span>Start Stream</span>';
        btn.classList.toggle('active', running);
    }
    if (dot) dot.classList.toggle('active', running);
    if (text) text.textContent = running ? 'Stream Live' : 'Stream Offline';
}

// ─── Analyze Text ──────────────────────────────────
function analyzeText() {
    const input = document.getElementById('analyzeInput');
    const text = input ? input.value.trim() : '';
    if (!text) { showToast('Please enter text to analyze', 'info'); return; }

    const btn = document.getElementById('btnAnalyze');
    if (btn) { btn.disabled = true; btn.innerHTML = '<span class="spinner"></span> Analyzing...'; }

    const xaiMethod = document.getElementById('xaiMethod')?.value || 'lime';
    const source = document.getElementById('sourceSelect')?.value || 'manual';

    fetch('/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, xai_method: xaiMethod, source })
    })
    .then(r => r.json())
    .then(data => {
        displayResult(data);
        addFeedItem(data);
        loadStats();
        showToast(data.result.prediction === 1 ? '⚠️ Cyberbullying Detected!' : '✅ Text appears safe', data.result.prediction === 1 ? 'danger' : 'success');
    })
    .catch(err => { console.error(err); showToast('Analysis failed', 'danger'); })
    .finally(() => {
        if (btn) {
            btn.disabled = false;
            btn.innerHTML = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.35-4.35"/></svg> Analyze';
        }
    });
}

// ─── Display Result ────────────────────────────────
function displayResult(data) {
    const section = document.getElementById('resultsSection');
    if (!section) return;
    section.style.display = 'block';

    const r = data.result;
    const isBully = r.prediction === 1;

    // Prediction badge
    const badge = document.getElementById('predictionBadge');
    badge.textContent = r.label;
    badge.className = `prediction-badge ${isBully ? 'bully' : 'safe'}`;

    // Details
    document.getElementById('predConfidence').textContent = (r.confidence * 100).toFixed(1) + '%';
    document.getElementById('predSeverity').textContent = r.severity;
    document.getElementById('predCategory').textContent = r.subcategory;
    document.getElementById('predLatency').textContent = r.latency_ms + ' ms';
    document.getElementById('predModel').textContent = r.model;

    // Confidence bar
    const bar = document.getElementById('confidenceBar');
    bar.style.width = (r.confidence * 100) + '%';

    // Prediction card styling
    const card = document.getElementById('predictionCard');
    card.style.borderColor = isBully ? 'rgba(244,63,94,0.3)' : 'rgba(34,197,94,0.3)';

    // Explanation
    const exp = data.explanation;
    document.getElementById('explanationMethod').textContent = `Method: ${exp.method}`;
    const featureBars = document.getElementById('featureBars');
    const features = exp.features || [];
    featureBars.innerHTML = features.slice(0, 12).map(f => `
        <div class="feature-row">
            <span class="feature-word">${f.word}</span>
            <div class="feature-bar-bg">
                <div class="feature-bar-fill ${f.weight > 0 ? 'positive' : 'negative'}"
                     style="width:${Math.min(Math.abs(f.weight) * 120, 100)}%"></div>
            </div>
            <span class="feature-weight">${f.weight > 0 ? '+' : ''}${f.weight.toFixed(3)}</span>
        </div>
    `).join('');

    // Attention heatmap
    const attn = data.attention;
    const heatmap = document.getElementById('attentionHeatmap');
    if (attn && attn.tokens) {
        heatmap.innerHTML = attn.tokens.map((token, i) => {
            const w = attn.weights[i] || 0;
            const r = Math.round(244 * w);
            const g = Math.round(63 + (197 - 63) * (1 - w));
            const b = Math.round(94 + (94 - 94) * (1 - w));
            return `<span class="attention-token" style="background:rgba(${r},${g},${b},${0.15 + w * 0.5});color:${w > 0.5 ? '#f1f5f9' : '#94a3b8'}" title="Weight: ${w.toFixed(3)}">${token}</span>`;
        }).join('');
    }

    section.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// ─── Feed Items ────────────────────────────────────
function addFeedItem(data) {
    const r = data.result || {};
    const p = data.post || {};
    const isBully = r.prediction === 1;

    feedItems.unshift({ ...r, ...p, timestamp: new Date().toISOString() });
    if (feedItems.length > 50) feedItems.pop();

    const feedList = document.getElementById('feedList');
    if (!feedList) return;

    // Remove empty state
    const empty = feedList.querySelector('.feed-empty');
    if (empty) empty.remove();

    const item = document.createElement('div');
    item.className = `feed-item ${isBully ? 'bully' : 'safe'}`;
    item.innerHTML = `
        <div class="feed-dot ${isBully ? 'bully' : 'safe'}"></div>
        <div class="feed-content">
            <div class="feed-text">${(r.text || p.text || '').substring(0, 100)}</div>
            <div class="feed-meta">
                <span>${isBully ? '⚠️ ' + r.label : '✅ Safe'}</span>
                <span>${((r.confidence || 0) * 100).toFixed(1)}%</span>
                <span>${r.severity || 'none'}</span>
                <span>${r.subcategory || 'N/A'}</span>
                <span class="source-badge source-${p.source || 'manual'}">${p.source || 'manual'}</span>
            </div>
        </div>
        <div class="feed-actions">
            ${p.id ? `
                <button class="btn-sm btn-confirm" onclick="moderatePost(${p.id},'confirmed')" title="Confirm">✓</button>
                <button class="btn-sm btn-reject" onclick="moderatePost(${p.id},'rejected')" title="Reject">✗</button>
            ` : ''}
        </div>
    `;
    feedList.insertBefore(item, feedList.firstChild);

    // Limit feed items in DOM
    while (feedList.children.length > 30) feedList.removeChild(feedList.lastChild);

    // Update feed count
    const countEl = document.getElementById('feedCount');
    if (countEl) countEl.textContent = `${feedItems.length} detections`;
}

// ─── Moderate Post ─────────────────────────────────
function moderatePost(id, action) {
    fetch('/api/moderate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ post_id: id, action: action })
    })
    .then(r => r.json())
    .then(() => {
        showToast(`Post ${action}`, action === 'confirmed' ? 'danger' : 'success');
        loadStats();
    });
}

// ─── Load Stats ────────────────────────────────────
function loadStats() {
    fetch('/api/statistics')
        .then(r => r.json())
        .then(data => {
            const d = data.detection;
            setValue('statTotal', d.total_processed);
            setValue('statFlagged', d.total_flagged);
            setValue('statSafe', d.total_safe);
            setValue('statPending', d.pending);
            setValue('alertCount', d.pending);
            updateCharts(d);
        })
        .catch(() => {});
}

function setValue(id, val) {
    const el = document.getElementById(id);
    if (el) el.textContent = val;
}

function updateAlertCount() {
    const el = document.getElementById('alertCount');
    if (el) el.textContent = parseInt(el.textContent || '0') + 1;
}

// ─── Charts ────────────────────────────────────────
function initCharts() {
    Chart.defaults.color = '#475569';
    Chart.defaults.borderColor = '#E2E8F0';

    const distCtx = document.getElementById('chartDistribution');
    if (distCtx) {
        charts.distribution = new Chart(distCtx, {
            type: 'doughnut',
            data: {
                labels: ['Cyberbullying', 'Safe'],
                datasets: [{ data: [0, 0], backgroundColor: ['#f43f5e', '#22c55e'], borderWidth: 0, borderRadius: 4 }]
            },
            options: { responsive: true, cutout: '65%', plugins: { legend: { position: 'bottom', labels: { padding: 16, usePointStyle: true } } } }
        });
    }

    const sevCtx = document.getElementById('chartSeverity');
    if (sevCtx) {
        charts.severity = new Chart(sevCtx, {
            type: 'bar',
            data: {
                labels: ['Low', 'Medium', 'High', 'Critical'],
                datasets: [{ label: 'Count', data: [0,0,0,0], backgroundColor: ['#06b6d4','#f59e0b','#f97316','#ef4444'], borderRadius: 6, barThickness: 28 }]
            },
            options: { responsive: true, plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true, ticks: { stepSize: 1 } } } }
        });
    }

    const srcCtx = document.getElementById('chartSources');
    if (srcCtx) {
        charts.sources = new Chart(srcCtx, {
            type: 'polarArea',
            data: {
                labels: ['Twitter', 'Reddit', 'Facebook'],
                datasets: [{ data: [0,0,0], backgroundColor: ['rgba(29,155,240,0.6)','rgba(255,107,53,0.6)','rgba(24,119,242,0.6)'], borderWidth: 0 }]
            },
            options: { responsive: true, plugins: { legend: { position: 'bottom', labels: { padding: 16, usePointStyle: true } } } }
        });
    }
}

function updateCharts(data) {
    if (charts.distribution) {
        charts.distribution.data.datasets[0].data = [data.total_flagged || 0, data.total_safe || 0];
        charts.distribution.update('none');
    }
    if (charts.severity && data.severity_breakdown) {
        const s = data.severity_breakdown;
        charts.severity.data.datasets[0].data = [s.low||0, s.medium||0, s.high||0, s.critical||0];
        charts.severity.update('none');
    }
    if (charts.sources && data.source_breakdown) {
        const src = data.source_breakdown;
        charts.sources.data.datasets[0].data = [src.twitter||0, src.reddit||0, src.facebook||0];
        charts.sources.update('none');
    }
}

// ─── Toast Notifications ───────────────────────────
function showToast(message, type = 'info') {
    const container = document.getElementById('toastContainer');
    if (!container) return;
    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    toast.textContent = message;
    container.appendChild(toast);
    setTimeout(() => { toast.style.opacity = '0'; toast.style.transform = 'translateX(30px)'; setTimeout(() => toast.remove(), 300); }, 3000);
}
