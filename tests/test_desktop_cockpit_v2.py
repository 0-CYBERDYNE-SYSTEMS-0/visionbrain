"""Tests for Desktop Vision Scout / Ground Control v2 cockpit and web_app hardening.

CI-safe: pure Python + FastAPI TestClient, zero MLX/model-weight dependencies.
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import re
import shutil
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).parent.parent
STATIC_INDEX = ROOT / "src" / "visionbrain" / "static" / "index.html"
WEB_APP_PY = ROOT / "src" / "visionbrain" / "web_app.py"


class TestDesktopCockpitV2HTML:
    """Verify v2 single-file cockpit bloat reduction, zero-CDN, 60fps renderer & contracts."""

    @pytest.fixture(scope="class")
    @staticmethod
    def html() -> str:
        return STATIC_INDEX.read_text(encoding="utf-8")

    def test_loc_reduction_under_1200(self, html: str):
        loc = len(html.splitlines())
        assert loc < 1200, f"expected index.html < 1200 LOC (>55% reduction from 2723), got {loc}"
        assert loc >= 700, f"unexpectedly tiny index.html ({loc} LOC)"

    def test_zero_external_http_or_cdn_urls(self, html: str):
        matches = re.findall(r"https?://[^\s'\"<>]+", html)
        assert matches == [], f"found forbidden external URLs in index.html: {matches}"
        assert "fonts.googleapis.com" not in html
        assert "fonts.gstatic.com" not in html

    def test_zero_leak_60fps_renderer_and_protocol_1_1(self, html: str):
        # Explicit GPU bitmap release + rAF coalescing + zero-copy decode + backpressure
        assert "prev.close()" in html
        assert "requestAnimationFrame" in html
        assert "pendingJpegView" in html
        assert "decodeInFlight" in html
        assert "new Uint8Array(buf, 12, jpegLen)" in html
        assert "alpha: false, desynchronized: true" in html
        assert "ResizeObserver" in html
        # Exact letterboxing + polygon_q16 zero-alloc path
        assert "function contentRect()" in html
        assert "polygon_q16" in html
        assert "INV_Q16" in html
        # Protocol 1.1 hello + adaptive.v2 + RF-DETR + readyState guard on liveSend
        assert "protocol_version: '1.1'" in html
        assert "geometry.polygon_q16.v1" in html
        assert "adaptive.v2" in html
        assert "set_adaptive" in html
        assert "adaptive_status" in html
        assert "'detr'" in html
        assert "RF-DETR" in html
        assert "WebSocket.OPEN" in html

    def test_dark_operator_palette_conf_slider_and_xss_safety(self, html: str):
        for token in ("#0e100d", "#151813", "#292d25", "#d4b572", "#f3eee2"):
            assert token in html
        # Fixed 0.05–0.95 confidence slider
        assert 'id="live-thresh" min="0.05" max="0.95"' in html
        # Safe markdown escaping; no raw untrusted innerHTML sinks
        assert "escHtml" in html
        inner_html_uses = re.findall(r"\.innerHTML\s*=", html)
        assert len(inner_html_uses) == 1
        assert "renderSafeMarkdown(" in html

    def test_keyboard_shortcuts_and_with_token_media_urls(self, html: str):
        for key_expr in ("'Escape'", "'/'", "' '", "'?'", "toggleConsole", "toggleZen", "liveSnapshot", "liveRecToggle", "cyclePreset", "stillZoomStep"):
            assert key_expr in html
        assert "withToken(`/api/job/${jid}/file/video`)" in html
        assert "withToken(`/api/job/${jid}/file/image`)" in html
        assert "withToken(`/api/job/${S.lastJobId}/file/${rk}`)" in html
        assert "withToken('/api/live/ws')" in html
        assert "/api/v2/export/dataset" in html

    def test_required_feedback_ids_present(self, html: str):
        for element_id in (
            "mission-run",
            "inspect-run", "ir-task", "ir-phase", "ir-elapsed", "ir-latest",
            "live-empty", "live-stall", "live-stats",
            "btn-live-ask", "btn-live-report",
        ):
            assert f'id="{element_id}"' in html, f"missing required id={element_id}"

    def test_embedded_javascript_parses_cleanly(self, html: str):
        node = shutil.which("node")
        if not node:
            pytest.skip("node not installed")
        m = re.search(r"<script>(.*)</script>", html, re.S)
        assert m is not None
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as fh:
            fh.write(m.group(1))
            tmp_js = Path(fh.name)
        try:
            proc = subprocess.run([node, "--check", str(tmp_js)], capture_output=True, text=True)
            assert proc.returncode == 0, f"JS syntax error: {proc.stderr}"
        finally:
            tmp_js.unlink(missing_ok=True)

    def test_f03_cockpit_controls_loc_and_zero_external_urls(self, html: str):
        """WHY: F03 adds privacy blur, diagnostics download, and multi-source filtering
        while preserving the single-file <1,250 LOC zero-CDN cockpit budget."""
        loc = len(html.splitlines())
        assert loc < 1250, f"expected index.html < 1250 LOC, got {loc}"
        assert re.findall(r"https?://[^\s'\"<>]+", html) == []
        for elem_id in ("export-privacy-blur", "btn-export-diagnostics", "live-source-filter"):
            assert f'id="{elem_id}"' in html, f"missing F03 control id={elem_id}"
        assert "/api/v2/diagnostics?format=zip" in html
        assert "privacy_blur" in html
        assert "buildSnapshotCanvas" in html

    def test_f03_js_source_filter_privacy_snapshot_and_diagnostics_in_node(self, html: str):
        """WHY: Verifies LIVE Hub multi-camera source filtering, privacy-blurred PNG
        snapshot isolation, privacy_blur dataset export flag, and header-authed
        diagnostics ZIP download directly in Node."""
        node = shutil.which("node")
        if not node:
            pytest.skip("node not installed")
        m = re.search(r"<script>(.*)</script>", html, re.S)
        assert m is not None
        script_src = m.group(1)
        harness = r"""
const assert = require('assert');
const vm = require('vm');

const createdCanvases = [];
const clipRects = [];
const fetchCalls = [];
const clickedAnchors = [];

function makeCtx(tag) {
  return {
    filter: 'none', imageSmoothingEnabled: true,
    setTransform() {}, fillRect() {}, drawImage() {}, save() {}, restore() {},
    measureText() { return { width: 10 }; }, fillText() {}, strokeRect() {},
    beginPath() {}, moveTo() {}, lineTo() {}, closePath() {}, fill() {}, stroke() {},
    setLineDash() {},
    rect(x, y, w, h) { this._lastRect = [x, y, w, h]; },
    clip() { if (this._lastRect) clipRects.push(this._lastRect); },
  };
}
function makeEl(id, tag = 'div') {
  const classes = new Set();
  const elCtx = makeCtx(tag);
  const el = {
    id, tagName: tag.toUpperCase(), value: '', checked: false, textContent: '', style: {}, children: [],
    dataset: {}, disabled: false, clientWidth: 1000, clientHeight: 500, width: 1000, height: 500,
    className: '', href: '', download: '',
    classList: {
      toggle(c, f) { const on = f === undefined ? !classes.has(c) : !!f; on ? classes.add(c) : classes.delete(c); return on; },
      add(c) { classes.add(c); }, remove(c) { classes.delete(c); }, contains(c) { return classes.has(c); }
    },
    focus() {},
    click() { if (this.tagName === 'A') clickedAnchors.push({ href: this.href, download: this.download }); },
    append(...ns) { this.children.push(...ns); },
    appendChild(n) { this.children.push(n); return n; },
    insertBefore(n, ref) { this.children.unshift(n); return n; },
    removeChild(n) { const i = this.children.indexOf(n); if (i >= 0) this.children.splice(i, 1); },
    replaceChildren(...ns) { this.children = [...ns]; },
    addEventListener() {},
    getContext() { return elCtx; },
    toDataURL() { return 'data:image/png;base64,FAKE'; },
    getBoundingClientRect() { return { left: 0, top: 0, width: 1000, height: 500 }; },
    get firstChild() { return this.children[0] || null; },
    get lastChild() { return this.children[this.children.length - 1] || null; },
  };
  if (tag.toLowerCase() === 'canvas') createdCanvases.push(el);
  return el;
}

const els = {};
const getEl = (id) => {
  if (!els[id]) {
    els[id] = makeEl(id, id === 'live-canvas' ? 'canvas' : id === 'live-source-filter' ? 'select' : 'div');
    if (id === 'live-source-filter') {
      const opt = makeEl('', 'option'); opt.value = '*'; opt.textContent = 'All sources';
      els[id].children.push(opt); els[id].value = '*';
    }
  }
  return els[id];
};
const ctx = {
  console, Math, Date, JSON, Array, Object, Set, Number, String, Boolean, RegExp, Error, Promise,
  parseInt, parseFloat, isNaN, isFinite, encodeURIComponent, setTimeout: () => 1, clearTimeout() {}, setInterval: () => 1, clearInterval() {},
  requestAnimationFrame: () => 1, Uint8Array, DataView, Blob: class {}, FormData: class {}, URLSearchParams,
  URL: { createObjectURL: () => 'blob:mock-1', revokeObjectURL() {} },
  WebSocket: { OPEN: 1 },
  fetch: async (url, opts) => {
    fetchCalls.push({ url, opts });
    return { ok: true, status: 200, blob: async () => ({ size: 16 }), json: async () => ({}) };
  },
  localStorage: { getItem: (k) => (k === 'vb.token' ? 'tok-secret-123' : null), setItem() {}, removeItem() {} },
  location: { hostname: '127.0.0.1', protocol: 'http:', host: '127.0.0.1:7860', search: '' },
  document: {
    body: makeEl('body', 'body'),
    getElementById: getEl,
    createElement: (tag) => makeEl('', tag),
    createTextNode: (t) => ({ nodeType: 3, textContent: String(t) }),
    createDocumentFragment: () => makeEl('frag'),
    querySelectorAll: () => [],
    addEventListener() {},
  },
  window: { devicePixelRatio: 1, addEventListener() {} },
};
vm.createContext(ctx);
vm.runInContext(script_src + '\n;this.__t = { LIVE, S, wireSocket, liveSourceFilterChange, buildSnapshotCanvas, liveSnapshot, exportDataset, downloadDiagnostics };', ctx);
const T = ctx.__t;

const mockWs = { readyState: 1, send() {} };
T.LIVE.ws = mockWs; T.LIVE.connected = true; T.LIVE.mode = 'hub';
T.LIVE.cssW = 1000; T.LIVE.cssH = 500; T.LIVE.frameW = 1000; T.LIVE.frameH = 500; T.LIVE.dpr = 1;
T.wireSocket(mockWs);

// 1. Source filter auto-populates from detections & status and filters per camera
mockWs.onmessage({ data: JSON.stringify({ type: 'detections', source_id: 'cam-1', infer_ms: 12, items: [{ label: 'person', score: 0.9, box: [0.1, 0.2, 0.3, 0.6] }, { label: 'pallet', score: 0.85, box: [0.6, 0.5, 0.9, 0.9] }] }) });
mockWs.onmessage({ data: JSON.stringify({ type: 'detections', source_id: 'cam-2', infer_ms: 15, items: [{ label: 'forklift', score: 0.8, box: [0.2, 0.2, 0.5, 0.5] }] }) });
mockWs.onmessage({ data: JSON.stringify({ type: 'status', source_slots: [{ source_id: 'cam-3' }, { source_id: 'cam-1' }] }) });

const opts = getEl('live-source-filter').children.map(o => o.value);
assert.deepStrictEqual(opts, ['*', 'cam-1', 'cam-2', 'cam-3']);

// Pin to cam-1 -> immediately shows cam-1 detections, ignores incoming cam-2 updates
getEl('live-source-filter').value = 'cam-1';
T.liveSourceFilterChange();
assert.deepStrictEqual(T.LIVE.lastDets.map(d => d.label), ['person', 'pallet']);
mockWs.onmessage({ data: JSON.stringify({ type: 'detections', source_id: 'cam-2', infer_ms: 10, items: [{ label: 'truck', score: 0.95, box: [0.1, 0.1, 0.4, 0.4] }] }) });
assert.deepStrictEqual(T.LIVE.lastDets.map(d => d.label), ['person', 'pallet']);

// 2. Privacy blur offscreen snapshot: unchecked -> live canvas; checked -> blurs ONLY person (not pallet)
getEl('export-privacy-blur').checked = false;
assert.strictEqual(T.buildSnapshotCanvas(), getEl('live-canvas'));

getEl('export-privacy-blur').checked = true;
clipRects.length = 0;
const off = T.buildSnapshotCanvas();
assert.notStrictEqual(off, getEl('live-canvas'));
assert.strictEqual(clipRects.length, 1);
assert.deepStrictEqual(clipRects[0], [100, 100, 200, 200]);

// Switching back to All sources restores latest cam-2 truck
getEl('live-source-filter').value = '*';
T.liveSourceFilterChange();
assert.deepStrictEqual(T.LIVE.lastDets.map(d => d.label), ['truck']);

// 3. Export dataset passes privacy_blur:true AND downloadDiagnostics uses header auth without token in URL
(async () => {
  T.S.lastJobId = 'job123';
  await T.exportDataset('coco_zip');
  const expCall = fetchCalls.find(c => c.url === '/api/v2/export/dataset');
  assert.ok(expCall);
  assert.strictEqual(JSON.parse(expCall.opts.body).privacy_blur, true);

  await T.downloadDiagnostics();
  const diagCall = fetchCalls.find(c => c.url === '/api/v2/diagnostics?format=zip');
  assert.ok(diagCall);
  assert.strictEqual(diagCall.opts.headers['X-Auth-Token'], 'tok-secret-123');
  assert.strictEqual(diagCall.url.includes('tok-secret-123'), false);
  assert.ok(clickedAnchors.some(a => a.download === 'visionbrain-diagnostics.zip'));
  console.log('F03_JS_BEHAVIORAL_OK');
})().catch(err => { console.error(err); process.exit(1); });
"""
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as fh:
            fh.write(f"const script_src = {json.dumps(script_src)};\n" + harness)
            tmp_js = Path(fh.name)
        try:
            proc = subprocess.run([node, str(tmp_js)], capture_output=True, text=True)
            assert proc.returncode == 0, f"F03 Node behavioral test failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
            assert "F03_JS_BEHAVIORAL_OK" in proc.stdout
        finally:
            tmp_js.unlink(missing_ok=True)

    def test_adaptive_protocol_pinned_exclude_and_intent_reset(self, html: str):
        send_fn = html.split("function sendAdaptive", 1)[1].split("function adaptiveExcludeTarget", 1)[0]
        assert "payload.pinned_exclude = LIVE.adaptive.excluded" in send_fn
        assert "payload.excluded" not in send_fn

        render_fn = html.split("function renderAdaptiveStatus", 1)[1].split("function syncAdaptiveUi", 1)[0]
        assert "Array.isArray(msg.pinned_exclude)" in render_fn
        assert "LIVE.adaptive.excluded = msg.pinned_exclude.slice()" in render_fn

        preset_fn = html.split("function adaptivePreset", 1)[1].split("function adaptiveToggle", 1)[0]
        assert "LIVE.adaptive.excluded = []" in preset_fn
        toggle_fn = html.split("function adaptiveToggle", 1)[1].split("function sendAdaptive", 1)[0]
        assert "LIVE.adaptive.excluded = []" in toggle_fn

    def test_hub_conf_and_masks_preserve_adaptive_v2(self, html: str):
        thresh_fn = html.split("function liveThresholdChange", 1)[1].split("function liveStreamChange", 1)[0]
        assert "LIVE.adaptive.enabled" in thresh_fn
        assert "preserve_adaptive: true" in thresh_fn
        preserve_call = thresh_fn.split("preserve_adaptive: true", 1)[0].rsplit("liveSend(", 1)[-1]
        assert "prompts:" not in preserve_call

        masks_fn = html.split("function liveMasksChange", 1)[1].split("function livePromptsNorm", 1)[0]
        assert "LIVE.adaptive.enabled" in masks_fn
        assert "preserve_adaptive = true" in masks_fn
        assert "set_task" in masks_fn
        assert "LIVE.mode !== 'hub'" in masks_fn

    def test_event_normalization_and_visible_hub_alerts(self, html: str):
        event_case = html.split("case 'event':", 1)[1].split("case 'capture':", 1)[0]
        assert "const ev = msg.event || msg;" in event_case
        assert "ev.detail || (ev.data && ev.data.message) || ''" in event_case
        assert "ev.kind === 'adaptive_alert'" in event_case
        assert "log(" in event_case
        assert "'adapt-alert'" in event_case
        assert "'adapt-status'" in event_case
        # Ensure #adapt-alert is inside #adapt-status and outside #live-zones-fold
        adapt_card = html.split('id="adapt-status"', 1)[1].split('</div>\n        </div>', 1)[0]
        assert 'id="adapt-alert"' in adapt_card
        assert html.index('id="adapt-alert"') < html.index('id="live-zones-fold"')

    def test_feed_entry_link_hardening(self, html: str):
        feed_fn = html.split("function feedEntry", 1)[1].split("function liveEventFeed", 1)[0]
        assert "a.rel = 'noopener noreferrer'" in feed_fn
        assert "a.target = '_blank'" in feed_fn
        assert "/^\\/(?!\\/)/" in feed_fn
        assert "/^https?:\\/\\//i" in feed_fn

    def test_js_behavioral_regression_in_node(self, html: str):
        node = shutil.which("node")
        if not node:
            pytest.skip("node not installed")
        m = re.search(r"<script>(.*)</script>", html, re.S)
        assert m is not None
        script_src = m.group(1)
        harness = r"""
const assert = require('assert');
const vm = require('vm');

function makeEl(id, tag = 'div') {
  const classes = new Set();
  return {
    id, tagName: tag.toUpperCase(), value: '', checked: false, textContent: '', style: {}, children: [],
    dataset: {}, disabled: false, clientWidth: 640, clientHeight: 360, width: 640, height: 360,
    className: '',
    classList: {
      toggle(c, f) { const on = f === undefined ? !classes.has(c) : !!f; on ? classes.add(c) : classes.delete(c); return on; },
      add(c) { classes.add(c); }, remove(c) { classes.delete(c); }, contains(c) { return classes.has(c); }
    },
    focus() {}, append(...ns) { this.children.push(...ns); }, appendChild(n) { this.children.push(n); return n; },
    insertBefore(n, ref) { this.children.unshift(n); return n; }, removeChild(n) { const i = this.children.indexOf(n); if (i >= 0) this.children.splice(i, 1); },
    replaceChildren(...ns) { this.children = [...ns]; }, addEventListener() {},
    getContext() { return { setTransform() {}, fillRect() {}, drawImage() {}, save() {}, restore() {}, measureText() { return { width: 10 }; }, fillText() {}, strokeRect() {}, beginPath() {}, moveTo() {}, lineTo() {}, closePath() {}, fill() {}, stroke() {}, setLineDash() {} }; },
    getBoundingClientRect() { return { left: 0, top: 0, width: 640, height: 360 }; },
    get firstChild() { return this.children[0] || null; },
    get lastChild() { return this.children[this.children.length - 1] || null; },
  };
}

const els = {};
const getEl = (id) => (els[id] ||= makeEl(id));
const sent = [];
const ctx = {
  console, Math, Date, JSON, Array, Object, Set, Number, String, Boolean, RegExp, Error, Promise,
  parseInt, parseFloat, isNaN, isFinite, encodeURIComponent, setTimeout: () => 1, clearTimeout() {}, setInterval: () => 1, clearInterval() {},
  requestAnimationFrame: () => 1, Uint8Array, DataView, Blob: class {}, FormData: class {}, URLSearchParams,
  WebSocket: { OPEN: 1 },
  localStorage: { getItem: () => null, setItem() {}, removeItem() {} },
  location: { hostname: '127.0.0.1', protocol: 'http:', host: '127.0.0.1:8000', search: '' },
  document: {
    body: makeEl('body', 'body'),
    getElementById: getEl,
    createElement: (tag) => makeEl('', tag),
    createTextNode: (t) => ({ nodeType: 3, textContent: String(t) }),
    createDocumentFragment: () => makeEl('frag'),
    querySelectorAll: () => [],
    addEventListener() {},
  },
  window: { devicePixelRatio: 1, addEventListener() {} },
};
vm.createContext(ctx);
vm.runInContext(script_src + '\n;this.__test = { LIVE, sendAdaptive, renderAdaptiveStatus, adaptivePreset, adaptiveToggle, adaptiveExcludeTarget, liveThresholdChange, liveMasksChange, wireSocket, feedEntry };', ctx);
const T = ctx.__test;

// Attach mock OPEN websocket
const mockWs = { readyState: 1, send(s) { sent.push(JSON.parse(s)); } };
T.LIVE.ws = mockWs; T.LIVE.connected = true; T.LIVE.mode = 'hub';
T.wireSocket(mockWs);

// 1. pinned_exclude & intent reset
getEl('adapt-intent').value = 'Watch roof damage';
T.adaptiveToggle();
assert.strictEqual(sent[0].type, 'set_adaptive');
assert.strictEqual(JSON.stringify(sent[0].pinned_exclude), '[]');
assert.strictEqual('excluded' in sent[0], false);

T.renderAdaptiveStatus({ enabled: true, state: 'active', targets: ['shingle', 'chimney'], pinned_exclude: ['cloud'] });
assert.strictEqual(JSON.stringify(T.LIVE.adaptive.excluded), '["cloud"]');

T.adaptiveExcludeTarget('chimney');
assert.strictEqual(JSON.stringify(sent[1].pinned_exclude), '["cloud","chimney"]');

T.adaptivePreset('Count pallets');
assert.strictEqual(JSON.stringify(T.LIVE.adaptive.excluded), '[]');
assert.strictEqual(JSON.stringify(sent[2].pinned_exclude), '[]');
assert.strictEqual(sent[2].intent, 'Count pallets');

// 2. CONF slider & MASKS toggle preserve adaptive v2 without prompts
sent.length = 0;
getEl('live-thresh').value = '0.42';
getEl('live-masks').checked = true;
getEl('live-prompts').value = 'person, car';
T.liveThresholdChange();
assert.strictEqual(sent.length, 1);
assert.strictEqual(sent[0].type, 'set_prompts');
assert.strictEqual(sent[0].preserve_adaptive, true);
assert.strictEqual(sent[0].threshold, 0.42);
assert.strictEqual(sent[0].task, 'segment');
assert.strictEqual('prompts' in sent[0], false);

sent.length = 0;
getEl('live-masks').checked = false;
T.liveMasksChange();
const sp = sent.find(m => m.type === 'set_prompts');
assert.ok(sp);
assert.strictEqual(sp.preserve_adaptive, true);
assert.strictEqual(sp.task, 'detect');
assert.strictEqual('prompts' in sp, false);

// 3. Hub flat event adaptive_alert normalization & visibility
mockWs.onmessage({ data: JSON.stringify({ type: 'event', kind: 'adaptive_alert', severity: 'advisory', data: { message: 'Missing shingles on ridge' } }) });
assert.strictEqual(getEl('adapt-status').style.display, 'block');
assert.strictEqual(getEl('adapt-alert').style.display, 'block');
assert.ok(getEl('adapt-alert').textContent.includes('Missing shingles on ridge'));
assert.ok(getEl('ops-log').children.some(c => c.textContent.includes('Missing shingles on ridge')));

// 4. Link hardening in feedEntry
getEl('live-events').children = [];
T.feedEntry('bad js', 'javascript:alert(1)');
T.feedEntry('bad proto-rel', '//evil.example/x');
T.feedEntry('good rel', '/api/clip/1.mp4');
const rows = getEl('live-events').children;
assert.strictEqual(rows.length, 3);
// newest first: good rel has <a> with rel='noopener noreferrer' and target='_blank'
const goodAnchor = rows[0].children[0].children[0];
assert.strictEqual(goodAnchor.tagName, 'A');
assert.strictEqual(goodAnchor.target, '_blank');
assert.strictEqual(goodAnchor.rel, 'noopener noreferrer');
assert.strictEqual(goodAnchor.href, '/api/clip/1.mp4');
// bad entries produced plain text (no <a> children)
assert.strictEqual(rows[1].children[0].children.length, 0);
assert.strictEqual(rows[2].children[0].children.length, 0);
console.log('JS_BEHAVIORAL_OK');
"""
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as fh:
            fh.write(f"const script_src = {json.dumps(script_src)};\n" + harness)
            tmp_js = Path(fh.name)
        try:
            proc = subprocess.run([node, str(tmp_js)], capture_output=True, text=True)
            assert proc.returncode == 0, f"Node behavioral test failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
            assert "JS_BEHAVIORAL_OK" in proc.stdout
        finally:
            tmp_js.unlink(missing_ok=True)

    def test_f03_cockpit_controls_loc_and_zero_external_urls(self, html: str):
        """WHY: F03 adds privacy blur, diagnostics download, and multi-source filtering
        while preserving the single-file <1,250 LOC zero-CDN cockpit budget."""
        loc = len(html.splitlines())
        assert loc < 1250, f"expected index.html < 1250 LOC, got {loc}"
        assert re.findall(r"https?://[^\s'\"<>]+", html) == []
        for elem_id in ("export-privacy-blur", "btn-export-diagnostics", "live-source-filter"):
            assert f'id="{elem_id}"' in html, f"missing F03 control id={elem_id}"
        assert "/api/v2/diagnostics?format=zip" in html
        assert "privacy_blur" in html
        assert "buildSnapshotCanvas" in html

    def test_f03_js_source_filter_privacy_snapshot_and_diagnostics_in_node(self, html: str):
        """WHY: Verifies LIVE Hub multi-camera source filtering, privacy-blurred PNG
        snapshot isolation, privacy_blur dataset export flag, and header-authed
        diagnostics ZIP download directly in Node."""
        node = shutil.which("node")
        if not node:
            pytest.skip("node not installed")
        m = re.search(r"<script>(.*)</script>", html, re.S)
        assert m is not None
        script_src = m.group(1)
        harness = r"""
const assert = require('assert');
const vm = require('vm');

const createdCanvases = [];
const clipRects = [];
const fetchCalls = [];
const clickedAnchors = [];

function makeCtx(tag) {
  return {
    filter: 'none', imageSmoothingEnabled: true,
    setTransform() {}, fillRect() {}, drawImage() {}, save() {}, restore() {},
    measureText() { return { width: 10 }; }, fillText() {}, strokeRect() {},
    beginPath() {}, moveTo() {}, lineTo() {}, closePath() {}, fill() {}, stroke() {},
    setLineDash() {},
    rect(x, y, w, h) { this._lastRect = [x, y, w, h]; },
    clip() { if (this._lastRect) clipRects.push(this._lastRect); },
  };
}
function makeEl(id, tag = 'div') {
  const classes = new Set();
  const elCtx = makeCtx(tag);
  const el = {
    id, tagName: tag.toUpperCase(), value: '', checked: false, textContent: '', style: {}, children: [],
    dataset: {}, disabled: false, clientWidth: 1000, clientHeight: 500, width: 1000, height: 500,
    className: '', href: '', download: '',
    classList: {
      toggle(c, f) { const on = f === undefined ? !classes.has(c) : !!f; on ? classes.add(c) : classes.delete(c); return on; },
      add(c) { classes.add(c); }, remove(c) { classes.delete(c); }, contains(c) { return classes.has(c); }
    },
    focus() {},
    click() { if (this.tagName === 'A') clickedAnchors.push({ href: this.href, download: this.download }); },
    append(...ns) { this.children.push(...ns); },
    appendChild(n) { this.children.push(n); return n; },
    insertBefore(n, ref) { this.children.unshift(n); return n; },
    removeChild(n) { const i = this.children.indexOf(n); if (i >= 0) this.children.splice(i, 1); },
    replaceChildren(...ns) { this.children = [...ns]; },
    addEventListener() {},
    getContext() { return elCtx; },
    toDataURL() { return 'data:image/png;base64,FAKE'; },
    getBoundingClientRect() { return { left: 0, top: 0, width: 1000, height: 500 }; },
    get firstChild() { return this.children[0] || null; },
    get lastChild() { return this.children[this.children.length - 1] || null; },
  };
  if (tag.toLowerCase() === 'canvas') createdCanvases.push(el);
  return el;
}

const els = {};
const getEl = (id) => {
  if (!els[id]) {
    els[id] = makeEl(id, id === 'live-canvas' ? 'canvas' : id === 'live-source-filter' ? 'select' : 'div');
    if (id === 'live-source-filter') {
      const opt = makeEl('', 'option'); opt.value = '*'; opt.textContent = 'All sources';
      els[id].children.push(opt); els[id].value = '*';
    }
  }
  return els[id];
};
const ctx = {
  console, Math, Date, JSON, Array, Object, Set, Number, String, Boolean, RegExp, Error, Promise,
  parseInt, parseFloat, isNaN, isFinite, encodeURIComponent, setTimeout: () => 1, clearTimeout() {}, setInterval: () => 1, clearInterval() {},
  requestAnimationFrame: () => 1, Uint8Array, DataView, Blob: class {}, FormData: class {}, URLSearchParams,
  URL: { createObjectURL: () => 'blob:mock-1', revokeObjectURL() {} },
  WebSocket: { OPEN: 1 },
  fetch: async (url, opts) => {
    fetchCalls.push({ url, opts });
    return { ok: true, status: 200, blob: async () => ({ size: 16 }), json: async () => ({}) };
  },
  localStorage: { getItem: (k) => (k === 'vb.token' ? 'tok-secret-123' : null), setItem() {}, removeItem() {} },
  location: { hostname: '127.0.0.1', protocol: 'http:', host: '127.0.0.1:7860', search: '' },
  document: {
    body: makeEl('body', 'body'),
    getElementById: getEl,
    createElement: (tag) => makeEl('', tag),
    createTextNode: (t) => ({ nodeType: 3, textContent: String(t) }),
    createDocumentFragment: () => makeEl('frag'),
    querySelectorAll: () => [],
    addEventListener() {},
  },
  window: { devicePixelRatio: 1, addEventListener() {} },
};
vm.createContext(ctx);
vm.runInContext(script_src + '\n;this.__t = { LIVE, S, wireSocket, liveSourceFilterChange, buildSnapshotCanvas, liveSnapshot, exportDataset, downloadDiagnostics };', ctx);
const T = ctx.__t;

const mockWs = { readyState: 1, send() {} };
T.LIVE.ws = mockWs; T.LIVE.connected = true; T.LIVE.mode = 'hub';
T.LIVE.cssW = 1000; T.LIVE.cssH = 500; T.LIVE.frameW = 1000; T.LIVE.frameH = 500; T.LIVE.dpr = 1;
T.wireSocket(mockWs);

// 1. Source filter auto-populates from detections & status and filters per camera
mockWs.onmessage({ data: JSON.stringify({ type: 'detections', source_id: 'cam-1', infer_ms: 12, items: [{ label: 'person', score: 0.9, box: [0.1, 0.2, 0.3, 0.6] }, { label: 'pallet', score: 0.85, box: [0.6, 0.5, 0.9, 0.9] }] }) });
mockWs.onmessage({ data: JSON.stringify({ type: 'detections', source_id: 'cam-2', infer_ms: 15, items: [{ label: 'forklift', score: 0.8, box: [0.2, 0.2, 0.5, 0.5] }] }) });
mockWs.onmessage({ data: JSON.stringify({ type: 'status', source_slots: [{ source_id: 'cam-3' }, { source_id: 'cam-1' }] }) });

const opts = getEl('live-source-filter').children.map(o => o.value);
assert.deepStrictEqual(opts, ['*', 'cam-1', 'cam-2', 'cam-3']);

// Pin to cam-1 -> immediately shows cam-1 detections, ignores incoming cam-2 updates
getEl('live-source-filter').value = 'cam-1';
T.liveSourceFilterChange();
assert.deepStrictEqual(T.LIVE.lastDets.map(d => d.label), ['person', 'pallet']);
mockWs.onmessage({ data: JSON.stringify({ type: 'detections', source_id: 'cam-2', infer_ms: 10, items: [{ label: 'truck', score: 0.95, box: [0.1, 0.1, 0.4, 0.4] }] }) });
assert.deepStrictEqual(T.LIVE.lastDets.map(d => d.label), ['person', 'pallet']);

// 2. Privacy blur offscreen snapshot: unchecked -> live canvas; checked -> blurs ONLY person (not pallet)
getEl('export-privacy-blur').checked = false;
assert.strictEqual(T.buildSnapshotCanvas(), getEl('live-canvas'));

getEl('export-privacy-blur').checked = true;
clipRects.length = 0;
const off = T.buildSnapshotCanvas();
assert.notStrictEqual(off, getEl('live-canvas'));
assert.strictEqual(clipRects.length, 1);
assert.deepStrictEqual(clipRects[0], [100, 100, 200, 200]);

// Switching back to All sources restores latest cam-2 truck
getEl('live-source-filter').value = '*';
T.liveSourceFilterChange();
assert.deepStrictEqual(T.LIVE.lastDets.map(d => d.label), ['truck']);

// 3. Export dataset passes privacy_blur:true AND downloadDiagnostics uses header auth without token in URL
(async () => {
  T.S.lastJobId = 'job123';
  await T.exportDataset('coco_zip');
  const expCall = fetchCalls.find(c => c.url === '/api/v2/export/dataset');
  assert.ok(expCall);
  assert.strictEqual(JSON.parse(expCall.opts.body).privacy_blur, true);

  await T.downloadDiagnostics();
  const diagCall = fetchCalls.find(c => c.url === '/api/v2/diagnostics?format=zip');
  assert.ok(diagCall);
  assert.strictEqual(diagCall.opts.headers['X-Auth-Token'], 'tok-secret-123');
  assert.strictEqual(diagCall.url.includes('tok-secret-123'), false);
  assert.ok(clickedAnchors.some(a => a.download === 'visionbrain-diagnostics.zip'));
  console.log('F03_JS_BEHAVIORAL_OK');
})().catch(err => { console.error(err); process.exit(1); });
"""
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as fh:
            fh.write(f"const script_src = {json.dumps(script_src)};\n" + harness)
            tmp_js = Path(fh.name)
        try:
            proc = subprocess.run([node, str(tmp_js)], capture_output=True, text=True)
            assert proc.returncode == 0, f"F03 Node behavioral test failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
            assert "F03_JS_BEHAVIORAL_OK" in proc.stdout
        finally:
            tmp_js.unlink(missing_ok=True)


class TestWebAppHardening:
    """Verify web_app.py cleanup, chunked upload, bounded logs, and event-driven SSE."""

    def test_unused_os_removed_and_no_80ms_poll_loop(self):
        src = WEB_APP_PY.read_text(encoding="utf-8")
        assert "\nimport os\n" not in src
        assert "asyncio.sleep(0.08)" not in src
        assert "asyncio.to_thread" in src

    def test_chunked_streaming_upload_writes_exact_bytes(self, monkeypatch, tmp_path):
        from visionbrain import web_app

        monkeypatch.delenv("VB_TOKEN", raising=False)
        monkeypatch.setattr(web_app, "UPLOADS", tmp_path)
        # 2.5 MiB payload crosses multiple 1 MiB chunks
        payload = (b"VisionBrainChunk" * 65536) + b"tail-bytes-12345"
        assert len(payload) > 1024 * 1024

        with TestClient(web_app.app) as client:
            r = client.post(
                "/api/upload",
                files={"file": ("aerial_clip.mp4", io.BytesIO(payload), "video/mp4")},
            )
        assert r.status_code == 200
        body = r.json()
        assert body["name"] == "aerial_clip.mp4"
        assert body["suffix"] == ".mp4"
        assert body["size"] == len(payload)
        saved = tmp_path / f"{body['file_id']}.mp4"
        assert saved.exists()
        assert saved.read_bytes() == payload

    def test_job_output_bounded_at_2000_lines_and_internal_keys_hidden(self, monkeypatch):
        from visionbrain import web_app

        monkeypatch.delenv("VB_TOKEN", raising=False)
        job = web_app._new_job("analyze")
        jid = job["id"]
        try:
            for i in range(2500):
                web_app._append_job_output(job, f"line-{i}")
            assert len(job["output"]) == 2000
            assert job["output"][0] == "line-500"
            assert job["output"][-1] == "line-2499"
            assert job["_output_dropped"] == 500

            with TestClient(web_app.app) as client:
                r = client.get(f"/api/job/{jid}")
            assert r.status_code == 200
            data = r.json()
            assert "_event" not in data
            assert "_output_dropped" not in data
            assert len(data["output"]) == 2000
        finally:
            web_app._jobs.pop(jid, None)

    def test_sse_event_driven_wakeup_streams_promptly(self, monkeypatch):
        from visionbrain import web_app

        monkeypatch.delenv("VB_TOKEN", raising=False)
        job = web_app._new_job("analyze")
        jid = job["id"]
        job["status"] = "running"
        job["phase"] = "tracking"
        job["started_at"] = time.time()

        async def _drive_stream() -> tuple[list[dict], float]:
            class DummyRequest:
                async def is_disconnected(self) -> bool:
                    return False

            resp = await web_app.stream_job(jid, DummyRequest())
            events: list[dict] = []

            async def producer() -> None:
                await asyncio.sleep(0.03)
                web_app._append_job_output(job, "Frame 1/2: 3 det")
                await asyncio.sleep(0.03)
                job["status"] = "done"
                job["phase"] = "done"
                web_app._notify_job(job)

            t0 = time.perf_counter()
            task = asyncio.create_task(producer())
            async for chunk in resp.body_iterator:
                text = chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk
                for ln in text.splitlines():
                    if ln.startswith("data:"):
                        events.append(json.loads(ln[len("data:"):]))
            await task
            return events, time.perf_counter() - t0

        try:
            events, elapsed = asyncio.run(_drive_stream())
            types = [e["type"] for e in events]
            assert "heartbeat" in types
            assert "log" in types
            assert types[-1] == "done"
            assert any(e.get("msg") == "Frame 1/2: 3 det" for e in events)
            # Event wakeup finishes well below the 1s heartbeat interval
            assert elapsed < 0.6, f"SSE wakeup took too long: {elapsed:.2f}s"
        finally:
            web_app._jobs.pop(jid, None)


class TestDatasetExportV2:
    """Test POST /api/v2/export/dataset for CSV, COCO/Colab ZIP, filtering, security & auth."""

    @staticmethod
    def _sample_detections_doc() -> dict:
        return {
            "video_path": "/tmp/flight.mp4",
            "resolution": "1000x500",
            "fps": 30.0,
            "processed_frames": 2,
            "frames": [
                {
                    "frame_index": 0,
                    "timestamp": 0.0,
                    "n_detections": 2,
                    "detections": [
                        {"label": "roof_damage", "score": 0.91, "track_id": 1, "bbox_xyxy": [100, 50, 300, 200], "source": "sam"},
                        {"label": "person", "score": 0.35, "track_id": 2, "bbox_xyxy": [400, 100, 460, 260], "source": "detr"},
                    ],
                },
                {
                    "frame_index": 5,
                    "timestamp": 0.167,
                    "n_detections": 1,
                    "detections": [
                        {"label": "roof_damage", "score": 0.82, "track_id": 1, "bbox_xyxy": [110, 55, 310, 205], "source": "sam"},
                    ],
                },
            ],
        }

    def test_export_csv_with_filtering(self, monkeypatch, tmp_path):
        from visionbrain import web_app

        monkeypatch.delenv("VB_TOKEN", raising=False)
        det_file = tmp_path / "exp1_detections.json"
        det_file.write_text(json.dumps(self._sample_detections_doc()))
        jid = "expjob01"
        web_app._jobs[jid] = {
            "id": jid, "kind": "analyze", "status": "done",
            "results": {"json": str(det_file)}, "output": [], "error": None,
        }
        try:
            with TestClient(web_app.app) as client:
                r = client.post(
                    "/api/v2/export/dataset",
                    json={"job_id": jid, "format": "csv", "min_conf": 0.5, "classes": ["roof_damage"]},
                )
            assert r.status_code == 200
            assert r.headers["content-type"].startswith("text/csv")
            rows = list(csv.DictReader(io.StringIO(r.text)))
            assert len(rows) == 2
            assert all(row["label"] == "roof_damage" for row in rows)
            assert float(rows[0]["width"]) == 200.0
            assert float(rows[0]["height"]) == 150.0
        finally:
            web_app._jobs.pop(jid, None)

    def test_export_coco_zip_valid_coco_1_0_and_zero_agpl(self, monkeypatch, tmp_path):
        from visionbrain import web_app

        monkeypatch.delenv("VB_TOKEN", raising=False)
        det_file = tmp_path / "exp2_detections.json"
        det_file.write_text(json.dumps(self._sample_detections_doc()))
        jid = "expjob02"
        web_app._jobs[jid] = {
            "id": jid, "kind": "analyze", "status": "done",
            "results": {"json": str(det_file)}, "output": [], "error": None,
        }
        try:
            with TestClient(web_app.app) as client:
                r = client.post(
                    "/api/v2/export/dataset",
                    json={"job_id": jid, "format": "coco_zip", "min_conf": 0.4},
                )
            assert r.status_code == 200
            assert r.headers["content-type"] == "application/zip"
            with zipfile.ZipFile(io.BytesIO(r.content), "r") as zf:
                names = set(zf.namelist())
                assert names == {
                    "_annotations.coco.json",
                    "class_names.json",
                    "dataset_manifest.json",
                    "README_COLAB.txt",
                }
                coco = json.loads(zf.read("_annotations.coco.json"))
                cls_names = json.loads(zf.read("class_names.json"))
                manifest = json.loads(zf.read("dataset_manifest.json"))
                readme = zf.read("README_COLAB.txt").decode("utf-8")
                extract_dir = tmp_path / "extracted_coco"
                extract_dir.mkdir()
                zf.extract("class_names.json", extract_dir)

            from visionbrain.rfdetr_inference import _read_class_names

            assert coco["info"]["version"] == "1.0"
            assert coco["licenses"][0]["name"] == "Apache-2.0"
            assert len(coco["images"]) == 2
            assert coco["images"][0]["width"] == 1000
            assert coco["images"][0]["height"] == 500
            # min_conf=0.4 drops the 0.35 person detection, leaving 2 roof_damage annotations
            assert len(coco["annotations"]) == 2
            ann0 = coco["annotations"][0]
            assert ann0["bbox"] == [100.0, 50.0, 200.0, 150.0]
            assert ann0["area"] == 30000.0
            assert ann0["iscrowd"] == 0
            # class_names.json MUST be a flat JSON list[str] compatible with RF-DETR loaders
            assert isinstance(cls_names, list)
            assert all(isinstance(c, str) for c in cls_names)
            assert cls_names == ["roof_damage"]
            assert _read_class_names(extract_dir) == ["roof_damage"]
            # Extra metadata lives in dataset_manifest.json
            assert manifest["id_to_name"] == {"1": "roof_damage"}
            assert manifest["count"] == 1
            assert manifest["license"] == "Apache-2.0"
            assert manifest["zero_agpl"] is True
            assert "rfdetr" in readme.lower()
            assert "agpl" not in readme.lower()
            assert "ultralytics" not in readme.lower()
        finally:
            web_app._jobs.pop(jid, None)

    def test_export_direct_live_items_with_normalized_box_and_polygon_q16(self, monkeypatch):
        from visionbrain import web_app

        monkeypatch.delenv("VB_TOKEN", raising=False)
        items = [
            {
                "label": "pallet",
                "score": 0.88,
                "box": [0.1, 0.2, 0.5, 0.7],
                "track_id": 7,
                "source": "detr",
                "polygon_q16": [6554, 13107, 32768, 13107, 32768, 45875],
            }
        ]
        with TestClient(web_app.app) as client:
            r = client.post(
                "/api/v2/export/dataset",
                json={"items": items, "format": "coco_zip", "width": 1000, "height": 500},
            )
        assert r.status_code == 200
        with zipfile.ZipFile(io.BytesIO(r.content), "r") as zf:
            coco = json.loads(zf.read("_annotations.coco.json"))
        assert len(coco["annotations"]) == 1
        ann = coco["annotations"][0]
        assert ann["bbox"] == [100.0, 100.0, 400.0, 250.0]
        assert len(ann["segmentation"]) == 1
        assert len(ann["segmentation"][0]) == 6

    def test_export_rejects_traversal_and_enforces_token_auth(self, monkeypatch):
        from visionbrain import web_app

        monkeypatch.delenv("VB_TOKEN", raising=False)
        with TestClient(web_app.app) as client:
            assert client.post("/api/v2/export/dataset", json={"job_id": "../etc/passwd", "format": "csv"}).status_code == 400
            assert client.post("/api/v2/export/dataset", json={"job_id": "a/b", "format": "csv"}).status_code == 400
            assert client.post("/api/v2/export/dataset", json={"job_id": "missingjob99", "format": "csv"}).status_code == 404
            assert client.post("/api/v2/export/dataset", json={"items": [], "format": "yolo_agpl"}).status_code == 400
            assert client.post("/api/v2/export/dataset", json={"items": [], "format": "csv", "min_conf": 2.0}).status_code == 400

        monkeypatch.setenv("VB_TOKEN", "topsecret")
        with TestClient(web_app.app) as client:
            assert client.post("/api/v2/export/dataset", json={"items": [], "format": "csv"}).status_code == 401
            assert client.post(
                "/api/v2/export/dataset",
                json={"items": [], "format": "csv"},
                headers={"X-Auth-Token": "wrong"},
            ).status_code == 401
            assert client.post(
                "/api/v2/export/dataset",
                json={"items": [], "format": "csv"},
                headers={"X-Auth-Token": "topsecret"},
            ).status_code == 200
            assert client.post(
                "/api/v2/export/dataset?token=topsecret",
                json={"items": [], "format": "csv"},
            ).status_code == 200


class TestPrivacyBlurAndDiagnosticsV2:
    """WHY: Commercial deployments require opt-in privacy redaction on exported
    media (persons/faces/plates blurred strictly inside target boxes) and a
    token-protected, strictly redacted support diagnostics bundle."""

    @staticmethod
    def _striped_png_bytes(width: int = 200, height: int = 200) -> bytes:
        import numpy as np
        from PIL import Image

        arr = np.zeros((height, width, 3), dtype=np.uint8)
        # High-frequency alternating bright/dark vertical stripes across the entire frame
        # so any blur inside an ROI produces a large, unmistakable pixel delta.
        for x in range(width):
            if (x // 2) % 2 == 0:
                arr[:, x] = (240, 30, 40)
            else:
                arr[:, x] = (20, 230, 220)
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
        return buf.getvalue()

    def test_apply_privacy_blur_modifies_target_box_and_preserves_outside_pixels(self):
        """WHY: Privacy blur must strongly degrade identifying detail inside matching
        boxes while leaving pixels outside (and non-matching classes like pallet)
        bit-identical so downstream defect/asset analysis stays uncorrupted."""
        import numpy as np
        from PIL import Image

        from visionbrain.web_app import apply_privacy_blur

        src_bytes = self._striped_png_bytes(200, 200)
        src_arr = np.array(Image.open(io.BytesIO(src_bytes)))

        # Normalized person box [0.1, 0.1, 0.45, 0.45] -> pixels [20:90, 20:90]
        # Non-matching pallet box [0.55, 0.55, 0.9, 0.9] -> pixels [110:180, 110:180]
        # Word-boundary traps ("template", "overhead") must NOT match "plate" or "head"!
        items = [
            {"label": "person", "box": [0.1, 0.1, 0.45, 0.45]},
            {"label": "pallet", "box": [0.55, 0.55, 0.9, 0.9]},
            {"label": "template", "box": [0.55, 0.1, 0.85, 0.4]},
            {"label": "overhead", "box": [0.1, 0.55, 0.4, 0.85]},
        ]
        out_bytes = apply_privacy_blur(src_bytes, items)
        out_arr = np.array(Image.open(io.BytesIO(out_bytes)))
        assert out_arr.shape == src_arr.shape

        # Inside person box [20:90, 20:90]: stripes are heavily blurred -> large pixel diff
        inside_diff = np.abs(out_arr[20:90, 20:90].astype(np.int16) - src_arr[20:90, 20:90].astype(np.int16))
        assert float(inside_diff.mean()) > 30.0, f"expected strong blur inside person box, got mean diff {inside_diff.mean():.2f}"
        # Variance inside the blurred interior drops sharply relative to original stripes
        assert float(out_arr[25:85, 25:85].std()) < float(src_arr[25:85, 25:85].std()) * 0.5

        # EVERY pixel outside [20:90, 20:90] must remain 100% bit-identical (lossless PNG)
        mask = np.ones((200, 200), dtype=bool)
        mask[20:90, 20:90] = False
        assert np.array_equal(out_arr[mask], src_arr[mask]), "pixels outside target blur box were modified!"

        # Non-matching classes only -> exact byte-for-byte identity (zero re-encode)
        untouched = apply_privacy_blur(src_bytes, [{"label": "pallet", "box": [0.1, 0.1, 0.5, 0.5]}])
        assert untouched == src_bytes

        # Pixel coordinates (>1) + token match ("license_plate") + bounds clamping
        px_out = apply_privacy_blur(
            src_bytes,
            [{"label": "license_plate", "bbox_xyxy": [-10, 120, 80, 250]}],
        )
        px_arr = np.array(Image.open(io.BytesIO(px_out)))
        assert float(np.abs(px_arr[120:200, 0:80].astype(np.int16) - src_arr[120:200, 0:80].astype(np.int16)).mean()) > 30.0
        px_mask = np.ones((200, 200), dtype=bool)
        px_mask[120:200, 0:80] = False
        assert np.array_equal(px_arr[px_mask], src_arr[px_mask])

    def test_export_dataset_privacy_blur_manifest_and_image_redaction(self, monkeypatch, tmp_path):
        """WHY: When exporting a COCO ZIP with privacy_blur=True, the manifest must
        record the redaction metadata and any associated still image on disk must
        blur sensitive detections even when class/confidence filters omit them from
        the exported training annotations."""
        import numpy as np
        from PIL import Image

        from visionbrain import web_app

        monkeypatch.delenv("VB_TOKEN", raising=False)
        still_path = tmp_path / "still_frame.png"
        src_bytes = self._striped_png_bytes(200, 200)
        still_path.write_bytes(src_bytes)
        src_arr = np.array(Image.open(io.BytesIO(src_bytes)))

        det_doc = {
            "resolution": "200x200",
            "fps": 30.0,
            "processed_frames": 1,
            "frames": [
                {
                    "frame_index": 0,
                    "timestamp": 0.0,
                    "detections": [
                        {"label": "roof_damage", "score": 0.91, "track_id": 1, "bbox_xyxy": [110, 110, 180, 180]},
                        # Lower-conf person excluded from exported annotations by min_conf/classes,
                        # yet MUST still be privacy-blurred on the exported image!
                        {"label": "person", "score": 0.35, "track_id": 2, "bbox_xyxy": [20, 20, 90, 90]},
                    ],
                }
            ],
        }
        det_file = tmp_path / "exp_blur_detections.json"
        det_file.write_text(json.dumps(det_doc))

        jid = "blurjob01"
        web_app._jobs[jid] = {
            "id": jid, "kind": "analyze", "status": "done",
            "results": {"json": str(det_file), "image": str(still_path)},
            "output": [], "error": None,
        }
        try:
            with TestClient(web_app.app) as client:
                # Invalid parameter types rejected cleanly
                assert client.post(
                    "/api/v2/export/dataset",
                    json={"job_id": jid, "format": "coco_zip", "privacy_blur": "yes"},
                ).status_code == 400
                assert client.post(
                    "/api/v2/export/dataset",
                    json={"job_id": jid, "format": "coco_zip", "privacy_blur": True, "blur_labels": "person"},
                ).status_code == 400

                # Export with privacy_blur=True + class/conf filter excluding person
                r = client.post(
                    "/api/v2/export/dataset",
                    json={
                        "job_id": jid,
                        "format": "coco_zip",
                        "min_conf": 0.5,
                        "classes": ["roof_damage"],
                        "privacy_blur": True,
                    },
                )
                assert r.status_code == 200
                with zipfile.ZipFile(io.BytesIO(r.content), "r") as zf:
                    assert zf.testzip() is None
                    names = set(zf.namelist())
                    assert "frame_000000.png" in names
                    manifest = json.loads(zf.read("dataset_manifest.json"))
                    coco = json.loads(zf.read("_annotations.coco.json"))
                    exported_img = zf.read("frame_000000.png")

                assert manifest["privacy_blur"] is True
                assert "person" in manifest["blur_labels"]
                assert "face" in manifest["blur_labels"]
                assert manifest["embedded_images"] == ["frame_000000.png"]
                assert coco["images"][0]["file_name"] == "frame_000000.png"
                assert len(coco["annotations"]) == 1

                exp_arr = np.array(Image.open(io.BytesIO(exported_img)))
                # Person box blurred even though filtered out of annotations
                assert float(np.abs(exp_arr[20:90, 20:90].astype(np.int16) - src_arr[20:90, 20:90].astype(np.int16)).mean()) > 30.0
                # Roof damage region and all other outside pixels untouched
                outside = np.ones((200, 200), dtype=bool)
                outside[20:90, 20:90] = False
                assert np.array_equal(exp_arr[outside], src_arr[outside])

                # Export with privacy_blur=False keeps embedded image bit-identical
                r_raw = client.post(
                    "/api/v2/export/dataset",
                    json={"job_id": jid, "format": "coco_zip", "privacy_blur": False},
                )
                assert r_raw.status_code == 200
                with zipfile.ZipFile(io.BytesIO(r_raw.content), "r") as zf:
                    raw_manifest = json.loads(zf.read("dataset_manifest.json"))
                    assert raw_manifest["privacy_blur"] is False
                    assert raw_manifest["blur_labels"] == []
                    assert zf.read("frame_000000.png") == src_bytes
        finally:
            web_app._jobs.pop(jid, None)

    def test_v2_diagnostics_json_and_zip_auth_and_redaction(self, monkeypatch, tmp_path):
        """WHY: GET /api/v2/diagnostics must require VB_TOKEN when enabled, emit a
        valid JSON/ZIP bundle with queue/disk/VLM/RF-DETR health, never import mlx,
        and guarantee zero secret or raw upload/image leakage."""
        import sys
        import visionbrain.gemma_inference as gi
        from visionbrain import web_app

        secret_vb_token = "vb-top-secret-token-998877"
        secret_api_key = "sk-live-vlm-api-secret-665544"
        secret_url_pw = "UrlP@ssWord443322"
        secret_query_key = "QuerySecret112233"
        secret_job_bearer = "JobLogBearer778899"

        monkeypatch.setenv("VB_TOKEN", secret_vb_token)
        monkeypatch.setattr(web_app, "UPLOADS", tmp_path)
        (tmp_path / "private_aerial_upload.jpg").write_bytes(b"\xff\xd8\xff\xe0SENSITIVE_RAW_IMAGE_BYTES")

        # Custom VLM settings with embedded URL password, query api_key, and saved api_key
        monkeypatch.setattr(
            gi,
            "load_vlm_settings",
            lambda: {
                "base_url": f"https://ops:{secret_url_pw}@vlm.example.internal:8443/v1?api_key={secret_query_key}",
                "model": "qwen2.5-vl",
                "api_key": secret_api_key,
            },
        )
        monkeypatch.setattr(gi, "custom_backend_configured", lambda: True)
        monkeypatch.setattr(gi, "available_backend", lambda: "custom")

        jid = "diagjob01"
        web_app._jobs[jid] = {
            "id": jid, "kind": "agent", "status": "done",
            "results": {}, "output": [f"Authorization: Bearer {secret_job_bearer}"], "error": None,
        }
        try:
            with TestClient(web_app.app) as client:
                # 1. Auth enforcement: 401 without token or with wrong token
                assert client.get("/api/v2/diagnostics").status_code == 401
                assert client.get("/api/v2/diagnostics?format=zip").status_code == 401
                assert client.get("/api/v2/diagnostics", headers={"X-Auth-Token": "wrong"}).status_code == 401

                # Invalid format -> 400
                assert client.get(
                    "/api/v2/diagnostics?format=xml",
                    headers={"X-Auth-Token": secret_vb_token},
                ).status_code == 400

                # 2. JSON diagnostics with X-Auth-Token
                r_json = client.get(
                    "/api/v2/diagnostics",
                    headers={"X-Auth-Token": secret_vb_token},
                )
                assert r_json.status_code == 200
                body = r_json.json()
                assert body["schema_version"] == "1.0"
                assert body["timestamp_utc"].endswith("Z")
                assert body["python_version"]
                assert body["platform"]
                assert body["uptime_s"] >= 0.0
                assert body["auth_enabled"] is True
                assert body["disk_free_mb"] > 0.0
                assert body["queue"]["total_jobs"] >= 1
                assert isinstance(body["queue"]["active"], int)
                assert isinstance(body["queue"]["queued"], int)
                assert body["vlm_backend"]["backend"] == "custom"
                assert body["vlm_backend"]["has_key"] is True
                assert body["vlm_backend"]["base_url"] == "https://***:***@vlm.example.internal:8443/v1?api_key=***"
                assert body["rfdetr_compat"]["zero_agpl"] is True
                assert "rfdetr-small" in body["rfdetr_compat"]["apache2_variants"]

                # 3. ZIP diagnostics with query token
                r_zip = client.get(f"/api/v2/diagnostics?format=zip&token={secret_vb_token}")
                assert r_zip.status_code == 200
                assert r_zip.headers["content-type"] == "application/zip"
                assert r_zip.headers["content-disposition"] == 'attachment; filename="visionbrain-diagnostics.zip"'
                with zipfile.ZipFile(io.BytesIO(r_zip.content), "r") as zf:
                    assert zf.testzip() is None
                    assert set(zf.namelist()) == {"diagnostics.json", "README.txt"}
                    diag_raw = zf.read("diagnostics.json")
                    readme_raw = zf.read("README.txt")

            assert b"\xff\xd8" not in diag_raw
            assert b"\xff\xd8" not in readme_raw
            all_text = "\n".join([r_json.text, diag_raw.decode("utf-8"), readme_raw.decode("utf-8")])
            for forbidden in (
                secret_vb_token,
                secret_api_key,
                secret_url_pw,
                secret_query_key,
                secret_job_bearer,
                "private_aerial_upload.jpg",
                "SENSITIVE_RAW_IMAGE_BYTES",
            ):
                assert forbidden not in all_text, f"secret or upload leaked in diagnostics: {forbidden!r}"

            # Diagnostics never imports mlx / mlx_vlm
            assert "mlx" not in sys.modules
            assert "mlx_vlm" not in sys.modules
        finally:
            web_app._jobs.pop(jid, None)
