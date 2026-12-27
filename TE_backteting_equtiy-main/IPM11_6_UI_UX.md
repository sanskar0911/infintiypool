# IPM11.6 — Light UI/UX update
This release is based on IPM11.5. It changes only the working frontend template and its strategy-builder JavaScript, with documentation and manual UI checks added. All 32 presets, 25 indicators, approved IPM8, API routes, data files and backtesting computations are unchanged.

## Start
Extract the full ZIP and open the internal project folder (the existing folder name remains `ipm11_3`), containing `src`, `strategy_builder`, and `data3`. With the project's Python dependencies installed:

```bash
python src/server.py
```
Open the localhost URL printed by the server. The optional small update package is for an unmodified IPM11.5 project; it verifies the prior files and backs up replacements.

## Signal Generation
- Stock Universe is followed immediately by the Signal Generation Method panel, then the criteria screener.
- Criterion-based mode shows the 380-parameter screener, current strategy setup, optimizer and recommendation controls. Strategy-based mode hides those criteria-only controls, retains selected stocks and screener state, and shows the selected strategy and its execution/sizing information. Select a method without being redirected; use the explicit Choose Strategy action to open Strategy Builder.
- The screener header, parameter library, rule cards, advanced options, KPI strip, buttons, result table and historical inspector now use the existing light blue and white palette. Success/warning/error text and badges retain semantic colors.
- The signal file generation/date range and backtester handoff are before the Buy/Sell candle chart, rather than forcing users past the chart to generate data.

## Strategy Builder
- Left-hand searchable catalogue, with category filter and all 10 categories grouped; 32 existing presets remain available. Desktop configuration and preview display alongside it; the layout stacks on narrower screens.
- Selected state, category and market context, readable entry/exit conditions, actual indicator parameters, trade settings and historical preview.
- Search supports strategy name, category, descriptions and indicator types; filters do not change the active strategy configuration.
- Explicit Use in Signal Generation validates the chosen configuration via the existing backend before returning to the Signal Generation method panel.
- Stale preview results are invalidated when configuration, preview symbol or date range changes. Existing API preview and saved-custom-strategy workflow are retained.
- Experience inspired by the general catalogue/configure/preview pattern of trading-analysis platforms, with InfinityPool's original light-blue visual identity and cash-equity functionality. No options payoff or options-leg builder was added.

## Verification
- Existing focused automated backend tests: 36 passed (19 strategy/integration, 9 existing indicators, 8 extended formulas/benchmark).
- Static HTML audit: unique element IDs, exact panel ordering, correct panel nesting, chart after generation, initial mode state and removed dark-screener palette. JavaScript syntax checks passed.
- Node DOM-interface smoke test using the actual local HTTP API: 32 presets across 10 groups, search and category filters, all preset selections, parameter edit/reset, criterion/strategy switching, preview and validated handoff passed. This is not a real browser rendering test.
- Browser launch was attempted using the installed Chromium wrapper, but the underlying Chromium executable is missing. Desktop/mobile screenshot, visual layout and real-browser interaction testing remain unverified. Responsive CSS is implemented, not visually certified.

Optional checks while the server is running:
```bash
python tests/manual/ui_structure_smoke.py  # requires lxml and Node
node tests/manual/ui_workflow_smoke.js http://127.0.0.1:8000
```
The original IPM11.5 backend documentation and dataset limitations still apply.
