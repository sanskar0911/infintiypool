#!/usr/bin/env python3
"""
apply_rules_patch.py

v2: Capital and allocation % are SHARED with Strategy Configuration (single source of truth).

Adds two panels to the Signal Generation page of the final UI (templates/terminal.html):
  4. Entry Conditions            (Price / Volume / Technicals / Fundamentals tabs)
  5. Trade Rules & Position Sizing

Placement: directly after "Fundamental Screening" and before "Current Strategy Configuration".

Usage (from your project root, in Terminal):
    python3 apply_rules_patch.py                       # patches src/templates/terminal.html
    python3 apply_rules_patch.py path/to/terminal.html # or give the path explicitly

Safe to re-run: it makes terminal.html.bak first and refuses to patch twice.
"""
import os, sys, shutil

CANDIDATES = ["src/templates/terminal.html", "templates/terminal.html", "terminal.html"]
path = sys.argv[1] if len(sys.argv) > 1 else next((p for p in CANDIDATES if os.path.isfile(p)), None)
if not path or not os.path.isfile(path):
    sys.exit("Could not find terminal.html. Pass its path as the first argument.")

with open(path, "r", encoding="utf-8", newline="") as f:
    html = f.read()

MARK = "RULES-PATCH"
if MARK in html:
    sys.exit("Already patched (found RULES-PATCH marker). Nothing to do.")

nl = "\r\n" if "\r\n" in html else "\n"

CSS = r"""
        /* RULES-PATCH:CSS — Entry Conditions + Trade Rules panels */
        .er-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(380px, 1fr)); gap: 10px 24px; margin-top: 14px; }
        .er-row { display: grid; grid-template-columns: 1fr 96px 96px 96px; gap: 8px; align-items: center; }
        .er-row > label { font-size: 12.5px; color: var(--text-primary); }
        .er-row.locked { opacity: .45; }
        .er-row input.er-hidden { visibility: hidden; }
        .er-chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
        .er-chip { font-size: 12px; padding: 3px 10px; border-radius: 14px; border: 1px solid var(--accent-blue); background: var(--surface-secondary); color: var(--text-primary); }
        .tr-row { display: flex; flex-wrap: wrap; gap: 16px; align-items: flex-end; }
        .tr-row + .tr-row { margin-top: 14px; }
        .tr-row .field-group { min-width: 150px; }
        .tr-row input[type="number"] { font-family: var(--font-mono); }
        .tr-error { color: var(--negative); font-size: 12px; margin-top: 10px; }
        @media (max-width: 900px) { .er-row { grid-template-columns: 1fr 90px 90px; } .er-row input[data-k="v2"] { grid-column: 3; } }
"""

HTML = r"""
            <!-- RULES-PATCH:HTML-BEGIN -->
            <!-- 4. Entry Conditions -->
            <div class="section-panel" id="sg-entry-panel">
                <div class="section-header">
                    <div class="section-title-group">
                        <h2 class="section-title">Entry Conditions (all must be true)</h2>
                        <span class="section-subtitle">Price, volume and technical rules evaluated daily per stock. Fundamental criteria are set in the Fundamental Screening panel above.</span>
                    </div>
                    <div class="section-actions">
                        <button class="btn btn-ghost btn-sm" onclick="sigRules.resetEntry()">Reset</button>
                    </div>
                </div>
                <div class="section-body">
                    <div class="tabs" id="er-tabs"></div>
                    <div class="er-grid" id="er-grid"></div>
                    <p class="field-hint" id="er-note" style="margin-top:10px;"></p>
                    <div class="er-chips" id="er-chips"></div>
                </div>
            </div>

            <!-- 5. Trade Rules & Position Sizing -->
            <div class="section-panel" id="sg-trade-rules-panel">
                <div class="section-header">
                    <div class="section-title-group">
                        <h2 class="section-title">Trade Rules &amp; Position Sizing</h2>
                        <span class="section-subtitle">Exit rules, entry/exit pricing and how much capital each signal receives.</span>
                    </div>
                    <div class="section-actions">
                        <button class="btn btn-ghost btn-sm" onclick="sigRules.resetTrade()">Reset</button>
                    </div>
                </div>
                <div class="section-body">
                    <div class="tr-row">
                        <div class="field-group">
                            <label class="config-k" for="tr-mode">Entry / exit price</label>
                            <select id="tr-mode">
                                <option value="next_open">Next day open</option>
                                <option value="close">Signal day close</option>
                            </select>
                        </div>
                        <div class="field-group">
                            <label class="config-k" for="tr-sl">Stop-loss %</label>
                            <input type="number" id="tr-sl" min="0" step="0.5" placeholder="off" style="width:110px;">
                        </div>
                        <div class="field-group">
                            <label class="config-k" for="tr-tp">Target %</label>
                            <input type="number" id="tr-tp" min="0" step="0.5" placeholder="off" style="width:110px;">
                        </div>
                        <div class="field-group">
                            <label class="config-k" for="tr-mh">Max hold (days)</label>
                            <input type="number" id="tr-mh" min="0" step="1" placeholder="off" style="width:110px;">
                        </div>
                        <div class="field-group">
                            <label class="config-k" for="tr-cx">Exit when entry condition turns off</label>
                            <select id="tr-cx">
                                <option value="1">Yes</option>
                                <option value="0">No</option>
                            </select>
                        </div>
                    </div>
                    <div class="tr-row">
                        <div class="field-group">
                            <label class="config-k" for="tr-cap">Initial capital (&#8377;)</label>
                            <input type="number" id="tr-cap" min="50000" max="10000000" step="50000" value="100000" style="width:150px;">
                        </div>
                        <div class="field-group">
                            <label class="config-k" for="tr-psz-mode">Position sizing</label>
                            <select id="tr-psz-mode">
                                <option value="pct_eq">% of current capital</option>
                                <option value="pct_init">% of initial capital</option>
                                <option value="fixed_amt">Fixed amount (&#8377;)</option>
                                <option value="fixed_qty">Fixed shares (qty)</option>
                            </select>
                        </div>
                        <div class="field-group">
                            <label class="config-k" for="tr-psz-val" id="tr-psz-lbl">Allocation %</label>
                            <input type="number" id="tr-psz-val" min="5" max="100" step="1" value="20" style="width:120px;">
                        </div>
                        <div class="field-group">
                            <label class="config-k" for="tr-cap-lim">Cash constraint</label>
                            <select id="tr-cap-lim">
                                <option value="1">Respect available cash</option>
                                <option value="0">Size every signal (no limit)</option>
                            </select>
                        </div>
                    </div>
                    <p class="field-hint" style="margin-top:10px;">Initial capital and allocation % are shared with Strategy Configuration: editing them here updates the Current Strategy Configuration summary, and vice versa. Fixed amount / fixed shares modes are collected but not yet applied by the backend.</p>
                    <div class="tr-error hidden" id="tr-error"></div>
                </div>
            </div>
            <!-- RULES-PATCH:HTML-END -->

"""

JS = r"""
        /* RULES-PATCH:JS — Entry Conditions + Trade Rules state (window.sigRules) */
        (function () {
            const $ = id => document.getElementById(id);
            const PARAMS = [
                { id: 'chg',    tab: 'Price',      label: 'Day change %',                     ph: '2' },
                { id: 'h52',    tab: 'Price',      label: '% Distance from 52 week high',     ph: '10' },
                { id: 'l52',    tab: 'Price',      label: '% Distance from 52 week low',      ph: '20' },
                { id: 'vol',    tab: 'Volume',     label: 'Day volume multiple of week',      ph: '2' },
                { id: 'rsi',    tab: 'Technicals', label: 'Day RSI',                          ph: '30', d: ['<', '35'] },
                { id: 'macd',   tab: 'Technicals', label: 'Day MACD minus Signal Line',       ph: '0' },
                { id: 'sma50',  tab: 'Technicals', label: '% LTP above 50D SMA',              ph: '0' },
                { id: 'sma200', tab: 'Technicals', label: '% LTP above 200D SMA',             ph: '0',  d: ['>', '0'] },
                { id: 'x50200', tab: 'Technicals', label: '% Distance 50D SMA over 200D SMA', ph: '0' }
            ];
            const TABS = ['Price', 'Volume', 'Technicals', 'Fundamentals'];
            const OPS = { '>': 'above', '<': 'below', b: 'between' };
            const OPSYM = { '>': '>', '<': '<', b: 'between' };
            let tab = 'Technicals';
            const state = {};

            function resetState() {
                PARAMS.forEach(p => { state[p.id] = { op: p.d ? p.d[0] : '>', v1: p.d ? p.d[1] : '', v2: '' }; });
            }
            resetState();

            function drawTabs() {
                $('er-tabs').innerHTML = TABS.map(t =>
                    `<button type="button" class="tab-btn ${t === tab ? 'active' : ''}" data-t="${t}">${t}</button>`).join('');
            }
            function drawFilters() {
                const grid = $('er-grid'), note = $('er-note');
                if (tab === 'Fundamentals') {
                    grid.innerHTML = '';
                    note.innerHTML = 'Fundamental criteria are applied through the <a href="#" id="er-goto-fund" style="color:var(--accent-blue);">Fundamental Screening</a> panel above (Debt and 5-year FCF parameters).';
                    const a = $('er-goto-fund');
                    if (a) a.onclick = e => { e.preventDefault(); const t = $('fund-data-status-banner'); if (t) t.scrollIntoView({ behavior: 'smooth', block: 'center' }); };
                    return;
                }
                note.textContent = 'Leave the value empty to skip a parameter. Filters are ANDed.';
                grid.innerHTML = PARAMS.filter(p => p.tab === tab).map(p => {
                    const s = state[p.id];
                    const opts = Object.keys(OPS).map(k => `<option value="${k}" ${s.op === k ? 'selected' : ''}>${OPS[k]}</option>`).join('');
                    return `<div class="er-row" data-id="${p.id}">
                        <label>${p.label}</label>
                        <select data-k="op">${opts}</select>
                        <input type="number" step="any" data-k="v1" placeholder="${p.ph}" value="${s.v1}">
                        <input type="number" step="any" data-k="v2" placeholder="max" value="${s.v2}" class="${s.op === 'b' ? '' : 'er-hidden'}">
                    </div>`;
                }).join('');
            }
            function active() {
                return PARAMS.filter(p => state[p.id].v1 !== '' && (state[p.id].op !== 'b' || state[p.id].v2 !== ''))
                    .map(p => ({ id: p.id, label: p.label, op: state[p.id].op, v1: +state[p.id].v1, v2: +state[p.id].v2 }));
            }
            function drawChips() {
                const a = active();
                $('er-chips').innerHTML = a.length
                    ? a.map(f => `<span class="er-chip">${f.label} ${OPSYM[f.op]} ${f.v1}${f.op === 'b' ? ' and ' + f.v2 : ''}</span>`).join('')
                    : '<span class="field-hint">No filters selected</span>';
            }

            $('er-tabs').addEventListener('click', e => {
                const t = e.target.dataset && e.target.dataset.t;
                if (t) { tab = t; drawTabs(); drawFilters(); }
            });
            $('er-grid').addEventListener('input', e => {
                const row = e.target.closest('.er-row');
                if (!row || !row.dataset.id) return;
                state[row.dataset.id][e.target.dataset.k] = e.target.value;
                if (e.target.dataset.k === 'op') row.querySelector('[data-k="v2"]').classList.toggle('er-hidden', e.target.value !== 'b');
                drawChips();
            });

            /* ---- Trade rules ---- */
            const isPct = () => /^pct_/.test($('tr-psz-mode').value);
            let fixedVal = 100000;   // value kept for fixed_amt / fixed_qty modes (not shared)

            function syncPsz() {
                const m = $('tr-psz-mode').value, el = $('tr-psz-val');
                $('tr-psz-lbl').textContent = m === 'fixed_amt' ? 'Amount per trade (\u20B9)' : m === 'fixed_qty' ? 'Shares per trade' : 'Allocation %';
                if (isPct()) { el.min = 5; el.max = 100; el.step = 1; el.value = strategyConfig.positionSizePct; el.placeholder = '20'; }
                else { el.min = 1; el.removeAttribute('max'); el.step = 'any'; el.value = fixedVal; el.placeholder = m === 'fixed_amt' ? '100000' : '100'; }
            }
            /* Pull shared values (capital, allocation %) from Strategy Configuration */
            function syncFromConfig() {
                $('tr-cap').value = strategyConfig.capital;
                if (isPct()) $('tr-psz-val').value = strategyConfig.positionSizePct;
            }
            /* Push edits made in this panel back into Strategy Configuration */
            function pushToConfig() {
                const cap = +$('tr-cap').value, pct = +$('tr-psz-val').value;
                let changed = false;
                if (cap >= 50000 && cap <= 10000000 && Math.round(cap) !== strategyConfig.capital) { strategyConfig.capital = Math.round(cap); changed = true; }
                if (isPct() && pct >= 5 && pct <= 100 && pct !== strategyConfig.positionSizePct) { strategyConfig.positionSizePct = pct; changed = true; }
                if (changed) { persistConfig(strategyConfig); renderStrategyConfigSummary(); }
            }
            $('tr-psz-mode').addEventListener('change', syncPsz);
            $('tr-cap').addEventListener('input', pushToConfig);
            $('tr-psz-val').addEventListener('input', () => { if (!isPct()) fixedVal = +$('tr-psz-val').value; pushToConfig(); });
            syncPsz();
            syncFromConfig();

            function getTradeRules() {
                return {
                    entry_price: $('tr-mode').value,
                    stop_loss_pct: +$('tr-sl').value || null,
                    target_pct: +$('tr-tp').value || null,
                    max_hold_days: +$('tr-mh').value || null,
                    exit_on_condition_off: $('tr-cx').value === '1',
                    initial_capital: +$('tr-cap').value,
                    sizing_mode: $('tr-psz-mode').value,
                    sizing_value: +$('tr-psz-val').value,
                    respect_cash: $('tr-cap-lim').value === '1'
                };
            }
            function validate() {
                const t = getTradeRules(), err = $('tr-error');
                let msg = '';
                if (!(t.initial_capital >= 50000 && t.initial_capital <= 10000000)) msg = 'Initial capital must be between \u20B950,000 and \u20B91,00,00,000.';
                else if (isPct() && !(t.sizing_value >= 5 && t.sizing_value <= 100)) msg = 'Allocation % must be between 5 and 100.';
                else if (!isPct() && !(t.sizing_value > 0)) msg = 'Position size must be greater than 0.';
                else if (active().length === 0) msg = 'Set at least one entry condition.';
                err.textContent = msg;
                err.classList.toggle('hidden', !msg);
                return msg || null;
            }

            window.sigRules = {
                getEntryConditions: () => active(),
                getTradeRules,
                getConfig: () => ({ entry_conditions: active(), trade_rules: getTradeRules() }),
                validate,
                syncFromConfig,
                resetEntry: () => { resetState(); drawFilters(); drawChips(); },
                resetTrade: () => {
                    $('tr-mode').value = 'next_open'; $('tr-sl').value = ''; $('tr-tp').value = ''; $('tr-mh').value = '';
                    $('tr-cx').value = '1'; $('tr-psz-mode').value = 'pct_eq'; $('tr-cap-lim').value = '1';
                    $('tr-cap').value = DEFAULT_STRATEGY_CONFIG.capital; $('tr-psz-val').value = DEFAULT_STRATEGY_CONFIG.positionSizePct;
                    fixedVal = 100000; pushToConfig(); syncPsz();
                    $('tr-error').classList.add('hidden');
                }
            };

            drawTabs(); drawFilters(); drawChips();
        })();

"""

def crlf(s):
    return s.replace("\r\n", "\n").replace("\n", nl)

anchor_html = "<!-- 4. Current Strategy Configuration Summary -->"
if html.count(anchor_html) != 1:
    sys.exit("Anchor for Current Strategy Configuration not found exactly once; aborting without changes.")
if html.count("    </style>") < 1 or html.rfind("    </script>") < 0:
    sys.exit("Could not locate </style> or last </script>; aborting without changes.")

# 1) HTML — insert before the strategy configuration panel (keep its leading indentation)
i = html.index(anchor_html)
line_start = html.rfind("\n", 0, i) + 1
html = html[:line_start] + crlf(HTML.lstrip("\n")) + html[line_start:]
html = html.replace(anchor_html, "<!-- 6. Current Strategy Configuration Summary -->", 1)

# 2) CSS — before first </style>
j = html.index("    </style>")
html = html[:j] + crlf(CSS.lstrip("\n")) + html[j:]

# 2b) Hook — re-sync the panel whenever the summary re-renders
hook_old = "if (timEl) timEl.innerText = c.executionTiming;"
if html.count(hook_old) != 1:
    sys.exit("Hook anchor (renderStrategyConfigSummary) not found exactly once; aborting without changes.")
html = html.replace(hook_old, hook_old + " if (window.sigRules) window.sigRules.syncFromConfig();", 1)

# 3) JS — before the LAST </script> (end of the main app script)
k = html.rfind("    </script>")
html = html[:k] + crlf(JS.lstrip("\n")) + html[k:]

shutil.copy2(path, path + ".bak")
with open(path, "w", encoding="utf-8", newline="") as f:
    f.write(html)
print(f"Patched {path}  (backup: {path}.bak)")
