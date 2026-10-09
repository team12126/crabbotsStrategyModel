"""Top-down 2D field map: replay MP4 and a single self-contained HTML replay."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from frctrack.analytics.interactions import Timeline
from frctrack.calibration.field import Field
from frctrack.output.render import VideoWriter

RED, BLUE = (60, 60, 225), (220, 120, 40)          # BGR
PX_PER_M = 60
PAD = 40


def draw_field(ax, field: Field) -> None:
    """Field outline, centre line, zones and obstacles on a matplotlib axis (metres)."""
    from matplotlib.patches import Polygon, Rectangle

    ax.add_patch(Rectangle((0, 0), field.length, field.width, fill=True, fc="#3b3f45", ec="white", lw=1.5, zorder=0))
    ax.plot([field.length / 2] * 2, [0, field.width], color="white", lw=1, alpha=0.6)
    for alliance, kinds in field.zones.items():
        col = "#e5484d" if alliance == "red" else "#3e8ed0"
        for kind, polys in kinds.items():
            for p in polys:
                ax.add_patch(Polygon(p, closed=True, fill=kind == "scoring", fc=col, alpha=0.12 if kind == "scoring" else 1,
                                     ec=col, lw=0.8, ls="--" if kind == "source" else "-"))
    for name, p in field.obstacles.items():
        ax.add_patch(Polygon(p, closed=True, fc="#e5484d" if "red" in name else "#3e8ed0", ec="white", lw=0.8))
    ax.set_xlim(-0.3, field.length + 0.3)
    ax.set_ylim(-0.3, field.width + 0.3)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")


def _to_px(xy: np.ndarray, field: Field) -> np.ndarray:
    """Field metres -> image pixels (y up on screen = +y field)."""
    xy = np.asarray(xy, float)
    return np.stack([PAD + xy[..., 0] * PX_PER_M, PAD + (field.width - xy[..., 1]) * PX_PER_M], axis=-1)


def field_canvas(field: Field) -> np.ndarray:
    w = int(field.length * PX_PER_M + 2 * PAD)
    h = int(field.width * PX_PER_M + 2 * PAD)
    img = np.full((h, w, 3), (38, 34, 32), np.uint8)
    corners = _to_px(np.array([[0, 0], [field.length, 0], [field.length, field.width], [0, field.width]]), field)
    cv2.fillPoly(img, [corners.astype(np.int32)], (70, 64, 59))
    cv2.polylines(img, [corners.astype(np.int32)], True, (230, 230, 230), 2)
    cl = _to_px(np.array([[field.length / 2, 0], [field.length / 2, field.width]]), field).astype(int)
    cv2.line(img, tuple(cl[0]), tuple(cl[1]), (160, 160, 160), 1)
    for alliance, kinds in field.zones.items():
        col = RED if alliance == "red" else BLUE
        for kind, polys in kinds.items():
            for p in polys:
                pts = _to_px(p, field).astype(np.int32)
                if kind == "scoring":
                    over = img.copy()
                    cv2.fillPoly(over, [pts], col)
                    img = cv2.addWeighted(over, 0.15, img, 0.85, 0)
                cv2.polylines(img, [pts], True, col, 1, cv2.LINE_AA)
    for name, p in field.obstacles.items():
        pts = _to_px(p, field).astype(np.int32)
        cv2.fillPoly(img, [pts], RED if "red" in name else BLUE)
        cv2.polylines(img, [pts], True, (240, 240, 240), 1, cv2.LINE_AA)
    return img


def replay_mp4(tl: Timeline, field: Field, out: Path, trail_s: float, title: str = "") -> None:
    base = field_canvas(field)
    hz = 1.0 / (tl.t[1] - tl.t[0]) if len(tl.t) > 1 else 10.0
    trail = int(trail_s * hz)
    writer = VideoWriter(out, (base.shape[1], base.shape[0]), hz)
    for i in range(len(tl.t)):
        img = base.copy()
        for k, (team, alliance) in enumerate(zip(tl.teams, tl.alliances)):
            col = RED if alliance == "red" else BLUE
            seg = tl.pos[max(0, i - trail):i + 1, k]
            for j in range(1, len(seg)):
                if np.isfinite(seg[j - 1]).all() and np.isfinite(seg[j]).all():
                    a = j / len(seg)
                    c = tuple(int(v * a + 70 * (1 - a)) for v in col)
                    p0, p1 = _to_px(seg[j - 1], field).astype(int), _to_px(seg[j], field).astype(int)
                    cv2.line(img, tuple(p0), tuple(p1), c, 2, cv2.LINE_AA)
            if np.isfinite(tl.pos[i, k]).all():
                p = tuple(_to_px(tl.pos[i, k], field).astype(int))
                cv2.circle(img, p, 13, col, -1, cv2.LINE_AA)
                cv2.circle(img, p, 13, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(img, str(team), (p[0] - 16, p[1] - 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                            cv2.LINE_AA)
        cv2.putText(img, f"{title}  t={tl.t[i]:6.1f}s", (PAD, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (235, 235, 235), 1,
                    cv2.LINE_AA)
        writer.write(img)
    writer.close()


def replay_html(tl: Timeline, field: Field, out: Path, title: str, trail_s: float,
                events: list[dict] | None = None) -> None:
    """One offline HTML file: inline data, canvas drawing, play/pause, speed, scrubbable timeline."""
    data = {
        "title": title, "length": field.length, "width": field.width, "trail": trail_s,
        "obstacles": {k: v.round(3).tolist() for k, v in field.obstacles.items()},
        "zones": {a: {k: [p.round(3).tolist() for p in ps] for k, ps in kinds.items()} for a, kinds in field.zones.items()},
        "t": [round(float(x), 2) for x in tl.t], "teams": tl.teams, "alliances": tl.alliances,
        "pos": [[[None if not np.isfinite(v) else round(float(v), 3) for v in tl.pos[i, k]] for k in range(len(tl.teams))]
                for i in range(len(tl.t))],
        "events": events or [],
    }
    out.write_text(_HTML.replace("__TITLE__", title).replace("__DATA__", json.dumps(data, separators=(",", ":"))),
                   encoding="utf-8")


_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__ field replay</title>
<style>
:root{--bg:#f6f7f9;--fg:#1d2127;--muted:#5d6672;--card:#ffffff;--line:#d9dde3;--carpet:#4a4f57;--red:#e5484d;--blue:#3e8ed0}
@media (prefers-color-scheme:dark){:root{--bg:#15171a;--fg:#e8eaed;--muted:#9aa3ad;--card:#1e2125;--line:#30343a;--carpet:#3b3f45}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.4 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:1200px;margin:0 auto;padding:16px}h1{font-size:18px;margin:0 0 4px}p.sub{margin:0 0 12px;color:var(--muted)}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px}
canvas{width:100%;height:auto;display:block;border-radius:6px}
.controls{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-top:10px}
button,select{font:inherit;color:var(--fg);background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:6px 12px;cursor:pointer}
input[type=range]{flex:1;min-width:160px}.time{font-variant-numeric:tabular-nums;min-width:90px}
.legend{display:flex;gap:14px;flex-wrap:wrap;margin-top:10px;color:var(--muted)}.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px;vertical-align:middle}
</style></head><body><main>
<h1>__TITLE__</h1><p class="sub">Top-down replay of tracked robot positions (metres, WPILib field frame). Drag the timeline to scrub.</p>
<div class="card"><canvas id="c" width="1240" height="640" aria-label="field replay"></canvas>
<div class="controls"><button id="play">Play</button><select id="speed"><option value="0.5">0.5x</option><option value="1" selected>1x</option><option value="2">2x</option><option value="4">4x</option></select>
<input id="seek" type="range" min="0" value="0" step="1" aria-label="timeline"><span class="time" id="time">0.0 s</span></div>
<div class="legend" id="legend"></div></div></main>
<script>
const D=__DATA__;const cv=document.getElementById('c'),ctx=cv.getContext('2d');
const seek=document.getElementById('seek'),tm=document.getElementById('time'),play=document.getElementById('play'),speed=document.getElementById('speed');
seek.max=D.t.length-1;const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const pad=20,sx=(cv.width-2*pad)/D.length,sy=(cv.height-2*pad)/D.width,s=Math.min(sx,sy);
const X=x=>pad+x*s,Y=y=>pad+(D.width-y)*s;const hz=D.t.length>1?1/(D.t[1]-D.t[0]):10,trail=Math.round(D.trail*hz);
D.teams.forEach((t,k)=>{const e=document.createElement('span');e.innerHTML=`<span class="dot" style="background:${D.alliances[k]=='red'?css('--red'):css('--blue')}"></span>${t}`;document.getElementById('legend').appendChild(e)});
function poly(p,fill,stroke,alpha){ctx.beginPath();p.forEach((q,i)=>i?ctx.lineTo(X(q[0]),Y(q[1])):ctx.moveTo(X(q[0]),Y(q[1])));ctx.closePath();
 if(fill){ctx.globalAlpha=alpha;ctx.fillStyle=fill;ctx.fill();ctx.globalAlpha=1}if(stroke){ctx.strokeStyle=stroke;ctx.stroke()}}
function draw(i){ctx.clearRect(0,0,cv.width,cv.height);ctx.fillStyle=css('--carpet');ctx.fillRect(X(0),Y(D.width),D.length*s,D.width*s);
 ctx.strokeStyle='#ddd';ctx.lineWidth=2;ctx.strokeRect(X(0),Y(D.width),D.length*s,D.width*s);ctx.lineWidth=1;
 ctx.beginPath();ctx.moveTo(X(D.length/2),Y(0));ctx.lineTo(X(D.length/2),Y(D.width));ctx.strokeStyle='rgba(255,255,255,.4)';ctx.stroke();
 for(const a in D.zones)for(const k in D.zones[a])D.zones[a][k].forEach(p=>poly(p,k=='scoring'?css(a=='red'?'--red':'--blue'):null,css(a=='red'?'--red':'--blue'),.15));
 for(const n in D.obstacles)poly(D.obstacles[n],css(n.includes('red')?'--red':'--blue'),'#fff',1);
 D.teams.forEach((team,k)=>{const col=css(D.alliances[k]=='red'?'--red':'--blue');
  for(let j=Math.max(1,i-trail);j<=i;j++){const a=D.pos[j-1][k],b=D.pos[j][k];if(a[0]==null||b[0]==null)continue;
   ctx.globalAlpha=(j-i+trail)/trail;ctx.strokeStyle=col;ctx.lineWidth=3;ctx.beginPath();ctx.moveTo(X(a[0]),Y(a[1]));ctx.lineTo(X(b[0]),Y(b[1]));ctx.stroke()}
  ctx.globalAlpha=1;ctx.lineWidth=1;const p=D.pos[i][k];if(p[0]==null)return;
  ctx.beginPath();ctx.arc(X(p[0]),Y(p[1]),11,0,7);ctx.fillStyle=col;ctx.fill();ctx.strokeStyle='#fff';ctx.stroke();
  ctx.fillStyle='#fff';ctx.font='600 12px system-ui';ctx.textAlign='center';ctx.fillText(team,X(p[0]),Y(p[1])-15)});
 tm.textContent=D.t[i].toFixed(1)+' s'}
let i=0,timer=null;seek.oninput=()=>{i=+seek.value;draw(i)};
play.onclick=()=>{if(timer){clearInterval(timer);timer=null;play.textContent='Play';return}play.textContent='Pause';
 timer=setInterval(()=>{i=(i+1)%D.t.length;seek.value=i;draw(i)},1000/(hz*+speed.value))};
speed.onchange=()=>{if(timer){play.click();play.click()}};
matchMedia('(prefers-color-scheme: dark)').addEventListener('change',()=>draw(i));draw(0);
</script></body></html>"""
