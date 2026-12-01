# Tensor geometry in Architecture

This document describes the selectable tensor view and its verification.

Architecture has fixed-label 2D/3D buttons in the canvas header. 2D is the default. Both presentations use the same checkpoint, selection and unit. A 3D URL uses `view=3d`. No private fixtures or reports are imported by the product.

Selecting `features.block2.conv` output unit 17 shows an exploded set of eight input-channel planes, each 3×3. The cells are screen-aligned squares; depth is confined to the isometric L2 overview. All 72 cell readouts were compared with a separate live human-session `read-tensor` response; 33 are negative and 39 positive in the frozen reference checkpoint. Every loaded cell at least 28 px wide prints text: four significant digits when they fit, compact exponent form for small or long values, and `0`/`−0` for exact zeros. Hover, pin and the inspector's existing `ValueGrid` preserve the backend's exact dtype-round-tripping text. Individual text colours are chosen from the rendered fill; the browser check measured a minimum 5.09:1 contrast. Nonfinite cells have a marker; values outside the colour domain have a corner notch.

Derived roles label `out 17`, `in 0…7`, `kh 0–2`, `kw 0–2`, with the existing provenance styling. Unknown roles remain `axis n`. The overview labels first/selected/last indices and its L2 domain. Its neutral connector leads to the selected plane set. Structural member cards show the actual group mappings (bias[17] and classifier columns 833–881) with neutral outlines, separate from value fills and measured Δ.

Rank-2 tensors show a full-shape plate at true aspect and an outlined rectangular window. The reference group selects the 10×49 band of `classifier.weight` at columns 833–881: 490 values. GraphIR supplies matching 7×7 spatial dimensions, so “Show as 7×7 per output” offers a labelled reshape of those same values without another request. Without that evidence, it remains a row/column heatmap. Non-group windows have a column-start control. Rank-1 tensors show a bounded row including the selected cell.

Scale reuses `scaleFor` and `ScaleLegend` unchanged, with the whole-tensor min/max/abs_p99 from a cached `read_tensor({tensor}, max_elems:1)` probe (reviewer Decision 1). Each new unit uses one bounded slice read; the initial tensor visit additionally fetches the range probe and bounded stats. Stats/range are cached for up to eight checkpoint/tensor pairs. The slice planner caps every read at 10,000 cells and never creates arrays with one item per full-tensor element. Reads, stats and diffs accept AbortSignal; stale selection work is aborted. The request ledger confirms one range probe, one overview request and one 72-value read on the first visit, with no repeated probe or overview during unit navigation.

`Compare with` performs a real `diff(values:true)` of the same bounded slice. Δ is **current checkpoint minus comparison checkpoint**, matching the existing TensorInspector's child-pane minus parent-pane convention; the IDs need not be parent/child in the catalog. The comparison copy in the browser check has channel 17 zeroed, so current reference minus comparison is positive/negative according to the original weights. The mask marks exactly 72 changed cells. No edit is inferred from zeros: an all-zero window is labelled as values, while measured changes require the diff response.

Approved design decisions and departures from the initial brief:

- **Decision 1:** the backend returns range over the supplied selection. A cached one-value whole-tensor probe supplies stable p99, rather than substituting stats min/max. `range_skipped` uses a labelled ±max from available per-unit stats; if no finite stats are available, the labelled window-only fallback remains. Each comparison tensor also gets a cached range probe so value scales can share both domains.
- **Interim A–G:** cells are never sheared; the selected 8-plane set fits in 4×2 without scrolling at 1366×768 and 1280×800. The initial Front/Top presets were removed as directed. The legend ramp is at least 160 px with a zero tick. Null factor names now print `packed 24 × 7 × 7`, not `packed null…`.
- **Decision 2:** Δ stacks below values on laptop canvases; above a measured 1,160 px canvas width it appears beside them. Both sets share geometry, order, cell size and one cursor, and each has its own labelled scale. A visible “measured Δ below” cue stays above the fold. Without comparison there is only the one-line prompt, not an empty panel.
- **Decision 3:** 3D and its text alternative say `scale: whole tensor`. The existing TensorInspector retains its selection-domain semantics and says `scale: this selection` beside its legend. The 72 values agree exactly. A controlled browser check supplies the same explicit, real API range to both views and confirms identical `scaleFor` legend output. That test does not change product scale behavior. Fallback labels replace the ordinary domain caption when applicable.

The canvas is one tab stop, `role=application` only while focused. Left/Right or brackets change unit; Up/Down change plane; Home/End reach the first/last unit; Enter pins; Esc focuses the exact ValueGrid; `t` opens the bounded selector in Tensors; `v` toggles the presentation. A polite live region reports selection, plane, range, value and Δ. All controls have visible focus. State changes are instant; no orbit or camera animation exists. Below a measured 1,180 px work area, the inspector stacks under the canvas with internal scrolling.

Loading retains geometry with hatched, unfilled cells. Binding describes structure, not checkpoint data: unbound and unused tensors read values normally and separately state that they have no structural connections. Unreadable dtypes send no value request. A read failure leaves geometry in place with an alert and retry. Empty cells, captions and readouts explicitly say values are not loaded, with no value scale until a read succeeds; overview statistics identify their own loaded state. Constant zeros, NaN/Inf and absent overview statistics have distinct labels. No captured reports, example PNGs, credentials or holdout data are part of `desktop/public` or the built renderer.

Review round 1 fixes: `v` focuses the newly mounted canvas in either direction; single-index chips say `out 17`; the canvas label uses the concise printed scale. An unchanged diff retains its aligned grid, prints `0`, and says “No measured change in this slice: Δ = 0 for all 72 values” without suggesting any changed outline. Changed bitwise cells retain their outline/hatch semantics. The optional 120 ms read settle delay is deferred; requests remain bounded, cached and abortable, with one slice request per unit key press.

## Verification and evidence

- `npm.cmd --prefix desktop run build`: passed.
- From `desktop/`, `node --experimental-strip-types --test *.test.mjs`: 29 passed on the product-only branch, including 8 focused tests for bounded windows, real index mapping, graph-backed reshape, nonzero output-axis layouts, rank-1/rank-2 windows, compact cell text and text contrast.
- `node desktop/tensor-navigator-browser-check.mjs <python-with-project-dependencies>`: passed in installed real Chrome on Windows. The kernel, classifier, delta, unbound and TensorInspector journeys use real tool responses. Deliberate HTTP failure and explicit-range injection are confined to the regression harness, not the product. Independent verification checked that the production build contained only app assets.

## Local preview

The normal Desktop launcher can use an existing workspace and the built renderer. For a Chrome/browser preview with a separate scratch workspace:

```powershell
npm.cmd --prefix desktop run build
<python-with-project-dependencies> desktop/tensor-navigator-preview.py --workspace .layerdelta/v06-owner-final --reference <existing-reference-fixture-directory> --port 5190 --seed-edited --open
```

Use an existing project Python environment containing the locked dependencies. Install the locked desktop dependencies first if absent: `npm.cmd --prefix desktop ci --no-audit --no-fund`.

The helper copies only the frozen reference fixture into private runtime storage if needed, attaches its builtin graph through the human API, and opens Architecture with a one-use launcher ticket. It prints only the ticket-free origin. `--seed-edited` registers a separate zero-channel-17 comparison copy with a small, unbound extra tensor, so both measured changes and values outside the graph can be inspected. The original checkpoint is untouched. No dataset archive download, sample-image read, model evaluation or holdout evaluation is needed. `--stdio` is reserved for the browser-check child pipe; do not log that stream. The fixture's dataset manifest stays in the private workspace and is never a product asset.

The browser harness uses an isolated Playwright Core scratch dependency. Copy an existing frozen reference fixture into `.layerdelta/v06-preview/reference` before running the harness. Install the scratch dependency without changing product dependencies:

```powershell
npm.cmd install --prefix .layerdelta/navigator-3d-qa playwright-core --no-save --package-lock=false --no-audit --no-fund
node desktop/tensor-navigator-browser-check.mjs <python-with-project-dependencies>
```

Limits: rank-1, rank-2 and rank-4 windows have geometry; other ranks show a clear message and remain inspectable in Tensors. Rank-2 windows cap at 16 rows × 64 columns, and repeated mappings show a labelled first block. Overview reads cover at most 2,048 units and 2^24 scanned elements; beyond 256 units the slab strip is bucketed structural geometry, with no invented aggregate L2 shade. At most eight tensor/scale cache entries are retained. Large or reshaped windows may scroll inside the canvas. No claim of large-model performance, screen-reader audio certification or packaged-WebView2 validation is made. An independent reviewer verified the final journeys in Chrome.

Reference: [Neuron Explorer](https://github.com/lyramakesmusic/neuron-explorer) shows a perspective layer map and face-on drill-down. This implementation takes legibility and fast data drill-down as the reference goals; it uses LayerDelta's existing tokens, isometric tensor planes and inspection semantics.
