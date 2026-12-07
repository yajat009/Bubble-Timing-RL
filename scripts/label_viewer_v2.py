# Experiment 1: click-to-label viewer for the blind clips (runs only on this computer).
# Usage (from the repo root): python scripts/label_viewer_v2.py [results/exp1_labels] [port]
# Then open http://localhost:8765. Every click saves to <folder>/labels.csv (clip,frame,x,category).
# Clips marked as finished are kept in <folder>/labeling_progress.json, so a clip with no events still counts as seen.
# The viewer only shows the PNGs. It does not read answer_key.json, run the detector, or analyze the images.
import csv, json, os, re, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

folder = sys.argv[1] if len(sys.argv) > 1 else "results/exp1_labels"
port = int(sys.argv[2]) if len(sys.argv) > 2 else 8765
CATEGORIES = ["departure", "unsure", "passing_bubble", "coalesced_liftoff", "condensing"]
LABELS, PROGRESS = f"{folder}/labels.csv", f"{folder}/labeling_progress.json"
clips = sorted(m[1] for f in os.listdir(folder) if (m := re.fullmatch(r"clip_(\d\d)\.png", f)))


def load():
    rows = []
    if os.path.exists(LABELS):
        rows = [{"clip": f"{int(r['clip']):02d}", "frame": int(r["frame"]), "x": float(r["x"]), "category": r["category"].strip()}
                for r in csv.DictReader(open(LABELS))]
    done = json.load(open(PROGRESS)) if os.path.exists(PROGRESS) else []
    return {"clips": clips, "labels": rows, "done": done}


def replace(path, text):
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def save(state):
    rows = []
    for r in state["labels"]:
        frame, x = int(r["frame"]), float(r["x"])
        if r["clip"] not in clips or r["category"] not in CATEGORIES or not 0 <= frame < 30:
            raise ValueError(f"bad label {r}")
        rows.append((r["clip"], frame, round(x), r["category"]))
    rows.sort()
    replace(LABELS, "clip,frame,x,category\n" + "".join(f"{c},{f},{x},{k}\n" for c, f, x, k in rows))
    replace(PROGRESS, json.dumps(sorted(set(state["done"]) & set(clips))))


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, kind, body):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        m = re.fullmatch(r"/clip_(\d\d)\.png", self.path)
        if self.path == "/":
            self.reply(200, "text/html; charset=utf-8", PAGE.encode())
        elif self.path == "/state":
            self.reply(200, "application/json", json.dumps(load()).encode())
        elif m and m[1] in clips:
            self.reply(200, "image/png", open(f"{folder}/clip_{m[1]}.png", "rb").read())
        else:
            self.reply(404, "text/plain", b"not found")

    def do_POST(self):
        if self.path != "/save" or self.headers.get("Content-Type") != "application/json":
            return self.reply(404, "text/plain", b"not found")
        try:
            save(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.reply(200, "text/plain", b"ok")
        except Exception as e:
            self.reply(400, "text/plain", str(e).encode())

    def log_message(self, *a):
        pass


PAGE = r"""<!doctype html><meta charset="utf-8"><title>Label bubble departures</title>
<style>
body{margin:0;background:#1d1f22;color:#e6e6e6;font:14px system-ui}
#bar{display:flex;gap:8px;align-items:center;padding:8px 14px;flex-wrap:wrap}
button{background:#33373c;color:#eee;border:1px solid #555;border-radius:6px;padding:6px 10px;font:inherit;cursor:pointer}
button.on{outline:2px solid #fff}
#main{padding:0 14px}canvas{display:block;width:100%;background:#fff}
#prev{opacity:.75;height:27vh}#cur{cursor:crosshair;height:32vh}
.cap{margin:4px 0 2px;color:#bbb}
#grid{display:grid;grid-template-columns:repeat(10,1fr);gap:4px;margin:8px 0}
#grid div{font-size:11px;cursor:pointer;border:2px solid transparent}#grid div.on{border-color:#4da3ff}
#list span{display:inline-block;margin:3px 6px 3px 0;padding:3px 8px;border-radius:5px;background:#33373c;cursor:pointer}
#err{display:none;background:#b3261e;padding:10px 14px;font-weight:600}
details{padding:4px 14px 8px;line-height:1.5}svg{background:#fff;margin-right:8px}figure{display:inline-block;margin:6px 10px 6px 0;width:200px;vertical-align:top}figcaption{font-size:12px}
</style>
<div id="err"></div>
<details id="help"><summary><b>The rule, with made-up drawings</b></summary>
A <b>departure</b> is the first frame where a bubble's main body no longer touches the bottom 2 rows (below the red line).
Ignore leftover fragments smaller than about 30% of the bubble. Click the bubble in that frame.
A bubble that is already off the wall in frame 0 left before the clip, so it gets no label.<br>
<figure><svg width="200" height="90"><ellipse cx="100" cy="52" rx="30" ry="36"/><path d="M0 82H200" stroke="red"/></svg><figcaption>Touches the bottom rows: not yet</figcaption></figure>
<figure><svg width="200" height="90"><ellipse cx="100" cy="36" rx="30" ry="26"/><path d="M96 55h8v35h-8z"/><path d="M0 82H200" stroke="red"/></svg><figcaption>Still joined by a neck: not yet</figcaption></figure>
<figure><svg width="200" height="90"><ellipse cx="100" cy="34" rx="30" ry="28"/><ellipse cx="100" cy="86" rx="7" ry="5"/><path d="M0 82H200" stroke="red"/></svg><figcaption>Body is off, small leftover stays: departure, if this is the first such frame</figcaption></figure>
<br><b>unsure</b>: you cannot decide. <b>passing_bubble</b>: a detached bubble passes close to a wall bubble.
<b>coalesced_liftoff</b>: one of two merged wall bubbles lifts off. <b>condensing</b>: a wall bubble shrinks and vanishes. Only departure rows are matched in scoring.
</details>
<div id="bar"><button id="back">◀ Clip</button><b id="title"></b><button id="next">Finished, next clip (Enter)</button><span id="cats"></span><span id="prog"></span></div>
<div id="main">
<div class="cap" id="pcap"></div><canvas id="prev" width="1485" height="462"></canvas>
<div class="cap" id="ccap"></div><canvas id="cur" width="1485" height="462"></canvas>
<div id="list"></div><div id="grid"></div></div>
<script>
// Panel boxes in the PNGs (the same in all clips). Each panel is 496 pixels wide and covers x = 88 to 424.
const LEFT=[46,588,1130,1672,2215], BOTTOM=[226,437,648,860,1071,1283], W=496, H=154, PX=496/336, X_LEFT=88;
const CATS=["departure","unsure","passing_bubble","coalesced_liftoff","condensing"], COLOR=["#1a9850","#e6a700","#3b7ddd","#a64dd6","#e0563b"];
const $=id=>document.getElementById(id); let S, c=0, f=0, cat=0, img=new Image(), queue=Promise.resolve();
function panel(cv,k,marks){const g=cv.getContext("2d");g.imageSmoothingEnabled=false;g.fillStyle="#fff";g.fillRect(0,0,cv.width,cv.height);
  if(k<0||!img.complete||!img.naturalWidth)return;
  g.drawImage(img,LEFT[k%5],BOTTOM[Math.floor(k/5)]-H+1,W,H,0,0,cv.width,cv.height);
  if(marks)for(const l of S.labels)if(l.clip==S.clips[c]&&l.frame==k){const x=(l.x-X_LEFT)*PX/W*cv.width,w=cv.width>600?3:2;
    g.fillStyle=COLOR[CATS.indexOf(l.category)];g.fillRect(x-w/2,0,w,cv.height);}}
function draw(){const id=S.clips[c];$("title").textContent=`Clip ${id} (${c+1} of ${S.clips.length})`+(S.done.includes(id)?" ✓":"");
  $("prog").textContent=`${S.done.length} of ${S.clips.length} finished`;
  $("pcap").textContent=f?`Frame ${f-1} (previous, for comparison)`:"No previous frame";$("ccap").textContent=`Frame ${f}: click a bubble here to label it · ← → change frame`;
  panel($("prev"),f-1,true);panel($("cur"),f,true);
  [...$("grid").children].forEach((d,k)=>{d.className=k==f?"on":"";panel(d.firstChild,k,true)});
  [...$("cats").children].forEach((b,k)=>b.className=k==cat?"on":"");
  $("list").innerHTML="";S.labels.filter(l=>l.clip==id).sort((a,b)=>a.frame-b.frame).forEach(l=>{const s=document.createElement("span");
    s.style.borderLeft="5px solid "+COLOR[CATS.indexOf(l.category)];s.textContent=`frame ${l.frame}, x ${Math.round(l.x)}, ${l.category}  ✕`;s.title="Remove";
    s.onclick=()=>{S.labels.splice(S.labels.indexOf(l),1);save();draw()};$("list").append(s)});}
function save(){const body=JSON.stringify(S);queue=queue.then(()=>fetch("/save",{method:"POST",headers:{"Content-Type":"application/json"},body}))
  .then(async r=>{if(!r.ok)throw Error(await r.text());$("err").style.display="none"}).catch(e=>{$("err").style.display="block";$("err").textContent="NOT SAVED: "+e.message+". Check that the viewer is still running."});}
function go(n){c=Math.max(0,Math.min(S.clips.length-1,n));f=0;img=new Image();img.onload=draw;img.src=`/clip_${S.clips[c]}.png`;draw()}
function finish(){const id=S.clips[c];if(!S.done.includes(id))S.done.push(id);save();if(S.done.length==S.clips.length)alert("All clips are finished and saved.");go(c+1)}
$("cur").onclick=e=>{const r=$("cur").getBoundingClientRect();S.labels.push({clip:S.clips[c],frame:f,x:Math.round(X_LEFT+(e.clientX-r.left)/r.width*W/PX),category:CATS[cat]});cat=0;save();draw()};
$("back").onclick=()=>go(c-1);$("next").onclick=e=>{e.target.blur();finish()};
CATS.forEach((k,i)=>{const b=document.createElement("button");b.textContent=`${i+1} ${k}`;b.style.borderLeft="6px solid "+COLOR[i];b.onclick=()=>{cat=i;b.blur();draw()};$("cats").append(b)});
for(let k=0;k<30;k++){const d=document.createElement("div"),v=document.createElement("canvas");v.width=495;v.height=154;d.append(v,String(k));d.onclick=()=>{f=k;draw()};$("grid").append(d)}
onkeydown=e=>{if(e.metaKey||e.ctrlKey||e.repeat&&e.key=="Enter")return;if(e.key=="ArrowRight")f=Math.min(29,f+1);else if(e.key=="ArrowLeft")f=Math.max(0,f-1);
  else if("12345".includes(e.key))cat=+e.key-1;else if(e.key=="Enter"&&e.target==document.body)return finish();else return;e.preventDefault();draw()};
fetch("/state").then(r=>r.json()).then(s=>{S=s;if(!S.labels.length&&!S.done.length)$("help").open=true;const n=S.clips.findIndex(x=>!S.done.includes(x));go(n<0?0:n)});
</script>"""

if __name__ == "__main__":
    print(f"{len(clips)} clips in {folder}. Open http://localhost:{port} (Ctrl+C stops it; labels are saved after every click)")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
