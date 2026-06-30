// ── Drag & drop ────────────────────────────────────────────────
const dropZone   = document.getElementById("dropZone");
const fileInput  = document.getElementById("fileInput");
const fileLabel  = document.getElementById("dropFilename");

dropZone.addEventListener("dragover", e => {
    e.preventDefault();
    dropZone.classList.add("dragover");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
dropZone.addEventListener("drop", e => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    const f = e.dataTransfer.files[0];
    if (f) {
        const dt = new DataTransfer();
        dt.items.add(f);
        fileInput.files = dt.files;
        fileLabel.textContent = f.name;
    }
});

fileInput.addEventListener("change", () => {
    fileLabel.textContent = fileInput.files[0]?.name ?? "";
});

// ── Helpers ─────────────────────────────────────────────────────
function escHtml(s) {
    return String(s)
        .replace(/&/g,"&amp;")
        .replace(/</g,"&lt;")
        .replace(/>/g,"&gt;");
}

function formatRule(raw) {
    return escHtml(raw).replace("→", `<span class="rule-arrow">→</span>`);
}

const TYPE_META = {
    "Sales→Sales":               { label: "Sales → Sales",                   cls: "group-sales-sales" },
    "Sales→OwnRevenue":          { label: "Sales → Revenue",                  cls: "group-sales-revenue" },
    "SalesRevPair→OtherRevenue": { label: "Sales + Revenue → Other Revenue",  cls: "group-sales-rev-pair" },
    "Financial":                 { label: "Financial Pattern",                cls: "group-financial" },
    "General":                   { label: "General Pattern",                  cls: "group-general" },
};

// ── Form submit ────────────────────────────────────────────────
document.getElementById("uploadForm").addEventListener("submit", async function (e) {
    e.preventDefault();

    const file      = fileInput.files[0];
    const outputSec = document.getElementById("outputSection");
    const output    = document.getElementById("output");
    const meta      = document.getElementById("outputMeta");
    const submitBtn = document.getElementById("submitBtn");

    if (!file) { alert("Please select a CSV file first."); return; }

    // Show loading in output section
    outputSec.classList.remove("hidden");
    document.querySelector(".hero").classList.add("hidden");
    output.innerHTML = `
        <div class="loading-wrap">
            <div class="spinner"></div>
            <p class="loading-text">Analysing dataset and mining rules…</p>
        </div>`;
    meta.innerHTML = `Processing <strong>${escHtml(file.name)}</strong>`;
    submitBtn.disabled = true;

    const formData = new FormData();
    formData.append("file", file);

    try {
        const response = await fetch("http://127.0.0.1:5000/upload", {
            method: "POST",
            body: formData,
        });

        if (!response.ok) {
            renderError(`Server returned HTTP ${response.status}. Make sure <code>python app.py</code> is running.`);
            return;
        }

        const data = await response.json();

        if (data.error) { renderError(data.error); return; }

        if (typeof data.data === "string") {
            renderEmpty(data.data);
            return;
        }

        if (!data.data || data.data.length === 0) {
            renderEmpty("No strong rules found for this dataset. Try a larger file or different thresholds.");
            return;
        }

        renderRules(data.data, data.suggestions || [], file.name);

    } catch (err) {
        console.error(err);
        renderError("Could not connect to the Flask server. Make sure <strong>python app.py</strong> is running on port 5000.");
    } finally {
        submitBtn.disabled = false;
    }
});

// ── Reset ───────────────────────────────────────────────────────
document.getElementById("resetBtn").addEventListener("click", () => {
    document.getElementById("outputSection").classList.add("hidden");
    document.querySelector(".hero").classList.remove("hidden");
    fileInput.value = "";
    fileLabel.textContent = "";
});

// ── Renderers ───────────────────────────────────────────────────
function renderError(msg) {
    document.getElementById("output").innerHTML = `
        <div class="state-card error">
            <div class="state-icon">✕</div>
            <div class="state-title">Something went wrong</div>
            <p class="state-sub">${msg}</p>
        </div>`;
    document.getElementById("outputMeta").innerHTML = "";
}

function renderEmpty(msg) {
    document.getElementById("output").innerHTML = `
        <div class="state-card">
            <div class="state-icon">○</div>
            <div class="state-title">No rules found</div>
            <p class="state-sub">${escHtml(msg)}</p>
        </div>`;
}

function renderRules(rules, suggestions, filename) {
    const output = document.getElementById("output");
    const meta   = document.getElementById("outputMeta");

    // ─ Stats bar
    const avgLift = (rules.reduce((s, r) => s + r.lift, 0) / rules.length).toFixed(2);
    const maxConf = (Math.max(...rules.map(r => r.confidence)) * 100).toFixed(0);
    const types   = new Set(rules.map(r => r.type || "General")).size;

    meta.innerHTML = `<strong>${rules.length}</strong> rules found in <strong>${escHtml(filename)}</strong>`;

    let html = `
        <div class="stats-bar">
            <div class="stat-chip">
                <div class="stat-chip-label">Total Rules</div>
                <div class="stat-chip-value">${rules.length}</div>
            </div>
            <div class="stat-chip">
                <div class="stat-chip-label">Avg Lift</div>
                <div class="stat-chip-value">${avgLift}</div>
            </div>
            <div class="stat-chip">
                <div class="stat-chip-label">Max Confidence</div>
                <div class="stat-chip-value">${maxConf}%</div>
            </div>
            <div class="stat-chip">
                <div class="stat-chip-label">Pattern Types</div>
                <div class="stat-chip-value">${types}</div>
            </div>
        </div>`;

    // ─ Group rules by type
    const grouped = {};
    rules.forEach(rule => {
        const t = rule.type || "General";
        if (!grouped[t]) grouped[t] = [];
        grouped[t].push(rule);
    });

    for (const [rtype, grpRules] of Object.entries(grouped)) {
        const meta2 = TYPE_META[rtype] || { label: rtype, cls: "group-general" };
        html += `
            <div class="rule-group">
                <div class="rule-group-header ${meta2.cls}">
                    <span class="rule-group-title">${meta2.label}</span>
                    <span class="rule-group-count">${grpRules.length}</span>
                </div>`;

        grpRules.forEach((rule, idx) => {
            const meaning = rule.meaning || "";
            const liftCls = rule.lift >= 1.5 ? "metric-lift strong" : "metric-lift";
            html += `
                <div class="rule-card" style="animation-delay:${idx * 40}ms">
                    <div class="rule-index">#${idx + 1} of ${grpRules.length}</div>
                    <div class="rule-expr">${formatRule(rule.rule)}</div>
                    <div class="rule-metrics">
                        <div class="metric-badge">SUPPORT <span>${rule.support}</span></div>
                        <div class="metric-badge metric-conf">CONFIDENCE <span>${(rule.confidence * 100).toFixed(1)}%</span></div>
                        <div class="metric-badge ${liftCls}">LIFT <span>${rule.lift}</span></div>
                    </div>
                    ${meaning ? `<div class="rule-meaning">${escHtml(meaning)}</div>` : ""}
                </div>`;
        });

        html += `</div>`;
    }

    // ─ Suggestions panel
    if (suggestions.length > 0) {
        const emojiRe = /^[\p{Emoji}]/u;
        html += `
            <div class="suggestions-panel">
                <div class="suggestions-label">AI Insights</div>
                <h2 class="suggestions-title">Key Recommendations</h2>
                <p class="suggestions-sub">Based on ${rules.length} rules mined from your dataset</p>
                <div class="suggestions-list">`;

        suggestions.forEach(s => {
            const emoji = s.match(emojiRe)?.[0] || "•";
            const text  = s.replace(/^[\p{Emoji}]\s*/u, "");
            html += `
                    <div class="suggestion-item">
                        <span class="suggestion-emoji">${emoji}</span>
                        <span>${escHtml(text)}</span>
                    </div>`;
        });

        html += `</div></div>`;
    }

    output.innerHTML = html;
}