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
