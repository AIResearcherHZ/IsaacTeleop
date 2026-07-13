# 调试可视化服务器:在本地开一个网页服务,示例运行时把手部骨骼和重定向后的关节角实时推送到浏览器 3D 显示。
# 使用:不单独运行,由示例(如 dex_bimanual_example.py)自动启动;示例跑起来后浏览器打开 http://localhost:8090 查看。

import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_PAGE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Hand Tracking Debug Viz</title>
<style>
  body { background:#111318; color:#e6e8ee; font-family:ui-monospace,Menlo,Consolas,monospace; margin:0; padding:16px; }
  h1 { font-size:16px; font-weight:600; margin:0 0 4px; }
  #status { font-size:12px; color:#8b93a7; margin-bottom:12px; }
  #status.stale { color:#e5534b; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
  .panel { background:#1a1d24; border:1px solid #2a2e38; border-radius:8px; padding:12px; }
  .panel h2 { font-size:13px; font-weight:600; margin:0 0 8px; display:flex; justify-content:space-between; }
  .panel h2 .track { font-weight:400; }
  .track.ok { color:#57ab5a; }
  .track.lost { color:#e5534b; }
  canvas.skel { width:100%; height:380px; display:block; background:#14161c; border-radius:4px; cursor:grab; }
  .hint { font-size:11px; color:#5c6478; margin-top:4px; }
  .row { display:grid; grid-template-columns:200px 1fr 70px; align-items:center; gap:8px; font-size:12px; margin:2px 0; }
  .row .name { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; color:#aeb6c8; }
  .bar { height:10px; background:#242833; border-radius:3px; position:relative; overflow:hidden; }
  .bar .fill { position:absolute; top:0; bottom:0; background:#4c9be8; }
  .bar .zero { position:absolute; top:0; bottom:0; left:50%; width:1px; background:#4a5065; }
  .val { text-align:right; }
</style>
</head>
<body>
<h1>Hand Tracking — Live Skeleton Debug</h1>
<div id="status">waiting for data…</div>
<div class="grid">
  <div class="panel">
    <h2><span>Raw hand skeleton (26 XR joints)</span><span>L: <span class="track" id="track-left">—</span>&nbsp; R: <span class="track" id="track-right">—</span></span></h2>
    <canvas class="skel" id="skel"></canvas>
    <div class="hint">拖动旋转 / 滚轮缩放。绿=左手,蓝=右手,红点=is_valid=0 的关节。</div>
  </div>
  <div class="panel">
    <h2><span>Retargeted joint angles (rad)</span></h2>
    <div id="left-bars"></div>
    <div style="height:8px"></div>
    <div id="right-bars"></div>
  </div>
</div>
<script>
const BONES = [
  [1,2],[2,3],[3,4],[4,5],
  [1,6],[6,7],[7,8],[8,9],[9,10],
  [1,11],[11,12],[12,13],[13,14],[14,15],
  [1,16],[16,17],[17,18],[18,19],[19,20],
  [1,21],[21,22],[22,23],[23,24],[24,25],
  [0,1]
];
const RANGE = 3.2;
let latest = null;
let yaw = 0.6, pitch = 0.3, zoom = 1.0;

const canvas = document.getElementById("skel");
let dragging = false, px = 0, py = 0;
canvas.addEventListener("mousedown", e => { dragging = true; px = e.clientX; py = e.clientY; });
window.addEventListener("mouseup", () => dragging = false);
window.addEventListener("mousemove", e => {
  if (!dragging) return;
  yaw += (e.clientX - px) * 0.01; pitch += (e.clientY - py) * 0.01;
  pitch = Math.max(-1.5, Math.min(1.5, pitch));
  px = e.clientX; py = e.clientY;
});
canvas.addEventListener("wheel", e => { e.preventDefault(); zoom *= e.deltaY > 0 ? 0.9 : 1.1; }, { passive: false });

function project(p, cx, cy, scale, center) {
  const x = p[0] - center[0], y = p[1] - center[1], z = p[2] - center[2];
  const cyaw = Math.cos(yaw), syaw = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const x1 = cyaw * x + syaw * z;
  const z1 = -syaw * x + cyaw * z;
  const y1 = cp * y - sp * z1;
  return [cx + x1 * scale, cy - y1 * scale];
}

function drawSkeleton() {
  const ctx = canvas.getContext("2d");
  const w = canvas.width = canvas.clientWidth * devicePixelRatio;
  const h = canvas.height = canvas.clientHeight * devicePixelRatio;
  ctx.clearRect(0, 0, w, h);
  if (!latest) { requestAnimationFrame(drawSkeleton); return; }

  const hands = [];
  if (latest.raw.left) hands.push({ data: latest.raw.left, color: "#57ab5a" });
  if (latest.raw.right) hands.push({ data: latest.raw.right, color: "#4c9be8" });

  const allPts = hands.flatMap(hd => hd.data.pos);
  if (allPts.length) {
    const center = [0, 1, 2].map(a => allPts.reduce((s, p) => s + p[a], 0) / allPts.length);
    let maxr = 0.05;
    for (const p of allPts) {
      const d = Math.hypot(p[0] - center[0], p[1] - center[1], p[2] - center[2]);
      if (d > maxr) maxr = d;
    }
    const scale = (Math.min(w, h) * 0.42 / maxr) * zoom;

    for (const hd of hands) {
      const pts2d = hd.data.pos.map(p => project(p, w / 2, h / 2, scale, center));
      ctx.strokeStyle = hd.color;
      ctx.lineWidth = 2 * devicePixelRatio;
      for (const [a, b] of BONES) {
        ctx.beginPath();
        ctx.moveTo(pts2d[a][0], pts2d[a][1]);
        ctx.lineTo(pts2d[b][0], pts2d[b][1]);
        ctx.stroke();
      }
      for (let i = 0; i < pts2d.length; i++) {
        ctx.fillStyle = hd.data.valid[i] ? hd.color : "#e5534b";
        ctx.beginPath();
        ctx.arc(pts2d[i][0], pts2d[i][1], (hd.data.valid[i] ? 3 : 4.5) * devicePixelRatio, 0, 7);
        ctx.fill();
      }
    }
  } else {
    ctx.fillStyle = "#5c6478";
    ctx.font = `${14 * devicePixelRatio}px ui-monospace`;
    ctx.textAlign = "center";
    ctx.fillText("no hand tracking data", w / 2, h / 2);
  }
  requestAnimationFrame(drawSkeleton);
}
requestAnimationFrame(drawSkeleton);

const els = {};
function makeRows(side, names) {
  const box = document.getElementById(side + "-bars");
  box.innerHTML = "";
  els[side] = names.map(n => {
    const row = document.createElement("div");
    row.className = "row";
    row.innerHTML = `<div class="name" title="${n}">${n}</div><div class="bar"><div class="zero"></div><div class="fill"></div></div><div class="val"></div>`;
    box.appendChild(row);
    return { fill: row.querySelector(".fill"), val: row.querySelector(".val") };
  });
}
function updateBars(side, vals) {
  const rows = els[side];
  for (let i = 0; i < rows.length; i++) {
    const v = vals[i] ?? 0;
    const frac = Math.max(-1, Math.min(1, v / RANGE));
    const f = rows[i].fill;
    if (frac >= 0) { f.style.left = "50%"; f.style.width = (frac * 50) + "%"; }
    else { f.style.left = (50 + frac * 50) + "%"; f.style.width = (-frac * 50) + "%"; }
    rows[i].val.textContent = v.toFixed(3);
  }
}

function setTrack(side, present) {
  const el = document.getElementById("track-" + side);
  el.textContent = present ? "tracked" : "LOST";
  el.className = "track " + (present ? "ok" : "lost");
}

let lastMsg = 0;
const status = document.getElementById("status");
setInterval(() => {
  const age = (performance.now() - lastMsg) / 1000;
  if (lastMsg && age > 1) { status.textContent = `stale: no data for ${age.toFixed(1)}s`; status.className = "stale"; }
}, 500);

const es = new EventSource("/stream");
es.onmessage = (e) => {
  const d = JSON.parse(e.data);
  latest = d;
  lastMsg = performance.now();
  status.textContent = `t = ${d.t.toFixed(1)}s | frame ${d.frame}`;
  status.className = "";
  setTrack("left", !!d.raw.left);
  setTrack("right", !!d.raw.right);
  for (const side of ["left", "right"]) {
    if (!els[side] || els[side].length !== d[side].length) makeRows(side, d.names[side]);
    updateBars(side, d[side]);
  }
};
</script>
</body>
</html>
"""


class DebugVizServer:
    def __init__(self, port=8090):
        self._port = port
        self._clients = []
        self._clients_lock = threading.Lock()
        self._httpd = None
        self._thread = None

    def start(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path == "/":
                    body = _PAGE.encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    q = queue.Queue(maxsize=10)
                    with server._clients_lock:
                        server._clients.append(q)
                    try:
                        while True:
                            msg = q.get()
                            if msg is None:
                                break
                            self.wfile.write(b"data: " + msg + b"\n\n")
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    finally:
                        with server._clients_lock:
                            if q in server._clients:
                                server._clients.remove(q)
                else:
                    self.send_error(404)

        self._httpd = ThreadingHTTPServer(("0.0.0.0", self._port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        print(f"Debug viz page: http://localhost:{self._port}/")

    def publish(
        self,
        frame,
        elapsed,
        left_names,
        right_names,
        left_vals,
        right_vals,
        left_raw=None,
        right_raw=None,
    ):
        msg = json.dumps(
            {
                "frame": frame,
                "t": elapsed,
                "names": {"left": list(left_names), "right": list(right_names)},
                "left": [float(v) for v in left_vals],
                "right": [float(v) for v in right_vals],
                "raw": {"left": left_raw, "right": right_raw},
            }
        ).encode()
        with self._clients_lock:
            clients = list(self._clients)
        for q in clients:
            try:
                q.put_nowait(msg)
            except queue.Full:
                pass

    def stop(self):
        with self._clients_lock:
            clients = list(self._clients)
            self._clients.clear()
        for q in clients:
            try:
                q.put_nowait(None)
            except queue.Full:
                pass
        if self._httpd:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread:
            self._thread.join(timeout=2)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
        return False
