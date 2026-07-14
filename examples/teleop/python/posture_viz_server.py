# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Zero-dependency 3D web visualizer for the VR + simulated-IMU posture teleop demo.

Serves a self-contained HTML page (stdlib HTTP + Server-Sent-Events, no external
JavaScript) that draws, in a hand-written canvas 3D renderer, the live state of the
pipeline: the robot skeleton driven by the PostureRetargeter IK joints, the IMU elbow
target points it chases, the waist orientation frame, and the VR controller
end-effector gizmos. Open http://localhost:<port> and drag to orbit, scroll to zoom.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class PostureVizServer:
    def __init__(self, port: int = 8091):
        self._port = port
        self._lock = threading.Lock()
        self._frame: dict = {"frame": 0, "elapsed": 0.0}
        self._clients: list = []
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def publish(self, payload: dict) -> None:
        with self._lock:
            self._frame = payload
            dead = []
            for q in self._clients:
                try:
                    q.append(payload)
                except Exception:
                    dead.append(q)
            for q in dead:
                self._clients.remove(q)

    def _handler_factory(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path == "/":
                    body = _PAGE_HTML.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    q: list = []
                    with server._lock:
                        server._clients.append(q)
                        q.append(server._frame)
                    try:
                        while True:
                            if q:
                                data = json.dumps(q.pop(0))
                                self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
                                self.wfile.flush()
                            else:
                                time.sleep(0.016)
                    except Exception:
                        with server._lock:
                            if q in server._clients:
                                server._clients.remove(q)
                else:
                    self.send_response(404)
                    self.end_headers()

        return Handler

    def start(self) -> "PostureVizServer":
        self._server = ThreadingHTTPServer(
            ("0.0.0.0", self._port), self._handler_factory()
        )
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        print(f"[viz] open http://localhost:{self._port} in a browser")
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    def __enter__(self) -> "PostureVizServer":
        return self.start()

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.stop()


_PAGE_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>VR + IMU Posture Teleop</title>
<style>
  html, body { margin: 0; height: 100%; background: #0b0f17; color: #cbd5e1;
               font-family: ui-monospace, Menlo, Consolas, monospace; overflow: hidden; }
  #c { display: block; width: 100vw; height: 100vh; }
  #hud { position: fixed; top: 12px; left: 14px; font-size: 12px; line-height: 1.5;
         background: rgba(15,23,42,0.66); padding: 10px 14px; border-radius: 8px;
         border: 1px solid #1e293b; white-space: pre; }
  #legend { position: fixed; bottom: 12px; left: 14px; font-size: 11px;
            background: rgba(15,23,42,0.66); padding: 8px 12px; border-radius: 8px;
            border: 1px solid #1e293b; }
  .k { color: #64748b; }
  .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%;
         margin-right: 6px; vertical-align: middle; }
</style>
</head>
<body>
<canvas id="c"></canvas>
<div id="hud">connecting…</div>
<div id="legend">
  <div><span class="dot" style="background:#38bdf8"></span>robot skeleton (IK joints)</div>
  <div><span class="dot" style="background:#f59e0b"></span>IMU elbow target</div>
  <div><span class="dot" style="background:#22c55e"></span>controller EE (green=valid / gray=inactive)</div>
  <div><span class="dot" style="background:#a78bfa"></span>waist orientation frame</div>
  <div style="margin-top:4px;color:#64748b">drag = orbit · wheel = zoom</div>
</div>
<script>
const cv = document.getElementById('c');
const ctx = cv.getContext('2d');
const hud = document.getElementById('hud');
let W = 0, H = 0;
function resize(){ W = cv.width = window.innerWidth; H = cv.height = window.innerHeight; }
window.addEventListener('resize', resize); resize();

let az = 0.6, el = 0.25, dist = 3.4;
const target = [0, 0.95, 0];
let dragging = false, px = 0, py = 0;
cv.addEventListener('mousedown', e => { dragging = true; px = e.clientX; py = e.clientY; });
window.addEventListener('mouseup', () => dragging = false);
window.addEventListener('mousemove', e => {
  if(!dragging) return;
  az -= (e.clientX - px) * 0.008; el += (e.clientY - py) * 0.008;
  el = Math.max(-1.4, Math.min(1.4, el)); px = e.clientX; py = e.clientY;
});
cv.addEventListener('wheel', e => { dist *= (1 + Math.sign(e.deltaY) * 0.1);
  dist = Math.max(1.2, Math.min(9, dist)); e.preventDefault(); }, {passive:false});

function camPos(){
  return [ target[0] + dist * Math.cos(el) * Math.sin(az),
           target[1] + dist * Math.sin(el),
           target[2] + dist * Math.cos(el) * Math.cos(az) ];
}
function project(p){
  const cam = camPos();
  const f = [target[0]-cam[0], target[1]-cam[1], target[2]-cam[2]];
  const fl = Math.hypot(f[0],f[1],f[2]); f[0]/=fl; f[1]/=fl; f[2]/=fl;
  let r = [f[2], 0, -f[0]]; const rl = Math.hypot(r[0],r[1],r[2]) || 1;
  r[0]/=rl; r[1]/=rl; r[2]/=rl;
  const u = [ r[1]*f[2]-r[2]*f[1], r[2]*f[0]-r[0]*f[2], r[0]*f[1]-r[1]*f[0] ];
  const d = [p[0]-cam[0], p[1]-cam[1], p[2]-cam[2]];
  const x = d[0]*r[0]+d[1]*r[1]+d[2]*r[2];
  const y = d[0]*u[0]+d[1]*u[1]+d[2]*u[2];
  const z = d[0]*f[0]+d[1]*f[1]+d[2]*f[2];
  if(z <= 0.02) return null;
  const fov = 1.6;
  return [ W/2 + (x/z) * fov * H, H/2 - (y/z) * fov * H, z ];
}
function line(a, b, color, width){
  const pa = project(a), pb = project(b); if(!pa || !pb) return;
  ctx.strokeStyle = color; ctx.lineWidth = width || 1;
  ctx.beginPath(); ctx.moveTo(pa[0],pa[1]); ctx.lineTo(pb[0],pb[1]); ctx.stroke();
}
function dot(p, color, rad){
  const pp = project(p); if(!pp) return;
  ctx.fillStyle = color; ctx.beginPath();
  ctx.arc(pp[0], pp[1], rad || 4, 0, Math.PI*2); ctx.fill();
}
function circle(p, color, rad){
  const pp = project(p); if(!pp) return;
  ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.globalAlpha = 0.9;
  ctx.beginPath(); ctx.arc(pp[0], pp[1], (rad||0.06)/pp[2]*1.6*H, 0, Math.PI*2);
  ctx.stroke(); ctx.globalAlpha = 1;
}

function qrot(q, v){
  const [x,y,z,w] = q;
  const tx = 2*(y*v[2]-z*v[1]), ty = 2*(z*v[0]-x*v[2]), tz = 2*(x*v[1]-y*v[0]);
  return [ v[0] + w*tx + (y*tz - z*ty),
           v[1] + w*ty + (z*tx - x*tz),
           v[2] + w*tz + (x*ty - y*tx) ];
}
function add(a,b){ return [a[0]+b[0],a[1]+b[1],a[2]+b[2]]; }
function rx(a,v){ const c=Math.cos(a),s=Math.sin(a);
  return [v[0], c*v[1]-s*v[2], s*v[1]+c*v[2]]; }
function rz(a,v){ const c=Math.cos(a),s=Math.sin(a);
  return [c*v[0]-s*v[1], s*v[0]+c*v[1], v[2]]; }

function drawGrid(){
  const n = 6, s = 0.4;
  ctx.globalAlpha = 0.5;
  for(let i=-n;i<=n;i++){
    line([i*s,0,-n*s],[i*s,0,n*s], '#1e293b', 1);
    line([-n*s,0,i*s],[n*s,0,i*s], '#1e293b', 1);
  }
  ctx.globalAlpha = 1;
  line([0,0,0],[0.3,0,0], '#ef4444', 2);
  line([0,0,0],[0,0.3,0], '#22c55e', 2);
  line([0,0,0],[0,0,0.3], '#3b82f6', 2);
}
function drawFrame(origin, q, len){
  const L = len || 0.18;
  line(origin, add(origin, qrot(q,[L,0,0])), '#ef4444', 2);
  line(origin, add(origin, qrot(q,[0,L,0])), '#22c55e', 2);
  line(origin, add(origin, qrot(q,[0,0,L])), '#3b82f6', 2);
}

const PELVIS = [0, 0.6, 0], TORSO = 0.45, SH = 0.2, ARM = 0.26;

function render(f){
  ctx.clearRect(0,0,W,H);
  drawGrid();
  if(!f || !f.joints){ return; }
  const j = f.joints;
  const wr = a => rx(j.waist, a);
  const chest = add(PELVIS, wr([0,TORSO,0]));
  line(PELVIS, chest, '#38bdf8', 5);
  dot(PELVIS, '#0ea5e9', 5); dot(chest, '#0ea5e9', 5);
  const lsh = add(chest, wr([ SH,0,0]));
  const rsh = add(chest, wr([-SH,0,0]));
  line(chest, lsh, '#38bdf8', 4); line(chest, rsh, '#38bdf8', 4);

  function arm(sh, pitch, roll, tgt){
    const local = rz(roll, rx(pitch, [0,-ARM,0]));
    const elbow = add(sh, wr(local));
    line(sh, elbow, '#38bdf8', 6);
    dot(sh, '#0ea5e9', 5); dot(elbow, '#60a5fa', 6);
    if(tgt){
      const tp = add(sh, [tgt[0],tgt[1],tgt[2]]);
      dot(tp, '#f59e0b', 5); circle(tp, '#f59e0b', 0.05);
      line(elbow, tp, '#f59e0b55', 1);
    }
  }
  arm(lsh, j.l_pitch, j.l_roll, f.targets ? f.targets.left : null);
  arm(rsh, j.r_pitch, j.r_roll, f.targets ? f.targets.right : null);

  if(f.waist_frame){ drawFrame(add(chest,[0,0.12,0]), f.waist_frame, 0.16); }

  if(f.ee){
    for(const side of ['left','right']){
      const e = f.ee[side]; if(!e) continue;
      const pos = [e[0], e[1], e[2]], q = [e[3],e[4],e[5],e[6]];
      const valid = f.ee[side+'_valid'];
      drawFrame(pos, q, 0.12);
      dot(pos, valid ? '#22c55e' : '#64748b', 6);
    }
  }

  const d = x => (x*180/Math.PI).toFixed(1).padStart(6);
  const cl = f.ee && f.ee.left_valid ? 'valid' : 'inactive';
  const cr = f.ee && f.ee.right_valid ? 'valid' : 'inactive';
  hud.textContent =
    `frame ${f.frame}   ${f.elapsed}s   ${f.fps || ''} fps\n` +
    `waist_pitch   ${d(j.waist)}°\n` +
    `L shoulder    pitch ${d(j.l_pitch)}°  roll ${d(j.l_roll)}°\n` +
    `R shoulder    pitch ${d(j.r_pitch)}°  roll ${d(j.r_roll)}°\n` +
    `L controller  ${cl}\n` +
    `R controller  ${cr}`;
}

let latest = null;
const es = new EventSource('/stream');
es.onmessage = ev => { try { latest = JSON.parse(ev.data); } catch(e){} };
es.onerror = () => { hud.textContent = 'stream disconnected'; };
function loop(){ render(latest); requestAnimationFrame(loop); }
loop();
</script>
</body>
</html>
"""
