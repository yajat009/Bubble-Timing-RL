# Step 1: click-to-label viewer for the blind tracker clips (runs only on this computer).
#   python scripts/label_fates_v2.py [folder] [port]        default results/tracker_labels 8766, then open http://localhost:8766
# Every answer is saved at once to <folder>/labels.csv (clip, fate, frame, seconds). Stop any time with Ctrl+C and start again later: it opens at the first clip without an answer.
# Shows only clips.json. It does not read the answer key or run the tracker.
import csv, json, os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
folder = sys.argv[1] if len(sys.argv) > 1 else "results/tracker_labels"; port = int(sys.argv[2]) if len(sys.argv) > 2 else 8766
FATES = ("rises", "merges", "shrinks", "stays", "cannot_tell"); DATA = open(f"{folder}/clips.json", "rb").read(); CLIPS = sorted(json.loads(DATA)["clips"]); LABELS = f"{folder}/labels.csv"


def load(): return {r["clip"].zfill(2): {"fate": r["fate"], "frame": int(r["frame"]) if r["frame"] else None, "seconds": float(r["seconds"] or 0)} for r in csv.DictReader(open(LABELS))} if os.path.exists(LABELS) else {}


def save(clip, a):
    assert clip in CLIPS and a["fate"] in FATES and ((a["fate"] == "rises") == (a["frame"] is not None)) and (a["frame"] is None or 1 <= int(a["frame"]) <= 33), a
    d = load(); d[clip] = {"fate": a["fate"], "frame": a["frame"], "seconds": round(min(float(a.get("seconds", 0)), 600), 1)}
    with open(LABELS + ".tmp", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["clip", "fate", "frame", "seconds"]); [w.writerow([k, v["fate"], "" if v["frame"] is None else v["frame"], v["seconds"]]) for k, v in sorted(d.items())]
    os.replace(LABELS + ".tmp", LABELS)


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, kind, body): self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        if self.path == "/": self.reply(200, "text/html; charset=utf-8", PAGE.encode())
        elif self.path == "/clips": self.reply(200, "application/json", DATA)
        elif self.path == "/labels": self.reply(200, "application/json", json.dumps(load()).encode())
        else: self.reply(404, "text/plain", b"not found")
    def do_POST(self):
        if self.path != "/save" or self.headers.get("Content-Type") != "application/json": return self.reply(404, "text/plain", b"not found")
        try: a = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); save(a["clip"], a); self.reply(200, "text/plain", b"ok")
        except Exception as e: self.reply(400, "text/plain", str(e).encode())
    def log_message(self, *a): pass


PAGE = r"""<!doctype html><meta charset="utf-8"><title>Follow the bubble</title>
<style>
body{margin:0;background:#1d1f22;color:#e9e9e9;font:15px system-ui;padding:10px 16px}
button{background:#33373c;color:#eee;border:1px solid #666;border-radius:6px;padding:8px 12px;font:inherit;cursor:pointer}button.on{background:#1f6feb;border-color:#9cc3ff}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:8px 0}canvas{background:#fff;image-rendering:pixelated}
#big{display:flex;gap:14px;align-items:flex-end}.cap{color:#bbb;margin-bottom:3px}
#strip{display:grid;grid-template-columns:repeat(17,1fr);gap:4px;margin-top:10px}#strip div{font-size:11px;text-align:center;cursor:pointer;border:2px solid transparent}#strip canvas{width:100%}#strip div.on{border-color:#4da3ff}
#err{display:none;background:#b3261e;padding:10px;font-weight:600}details{line-height:1.5;max-width:1000px}kbd{background:#444;border-radius:4px;padding:1px 6px}
</style><div id="err"></div>
<details id="help"><summary><b>What to do</b></summary>
Black is vapor, the bottom edge is the hot wall. Follow the bubble outlined in <b style="color:#ff9d3b">orange</b> in frame 0 and say what happens to it <b>by frame 30</b>.
The outline is shown only in frame 0; after that you follow it by eye. Frames 31–33 are there only to check that a rise lasts.<br>
<b>1 Rises</b>: it is off the wall, its middle is above the dashed line, and it is still off the wall 3 frames later. Go to the <b>first</b> such frame, then press 1.<br>
<b>2 Merges</b>: it joins a bubble bigger than itself. If it only swallows a smaller one, keep following it. <b>3 Shrinks away</b>: it vanishes or is down to a few cells.<br>
<b>4 Stays</b>: none of these by frame 30. If it lifts off but comes back to the wall, keep following it. <b>5 Cannot tell</b>: you lost track of which bubble it is.<br>
If it splits, follow the bigger piece. Go with what you see; do not try to guess what a program would say.</details>
<div class="row"><button id="back">◀ Back</button><b id="title"></b><span id="prog"></span><span style="color:#bbb"><kbd>←</kbd> <kbd>→</kbd> frame · <kbd>space</kbd> play · <kbd>1</kbd>–<kbd>5</kbd> answer and go on</span></div>
<div id="big"><div><div class="cap" id="pc"></div><canvas id="prev" width="384" height="288"></canvas></div><div><div class="cap" id="cc"></div><canvas id="cur" width="768" height="576"></canvas></div></div>
<div class="row" id="ans"></div><div id="strip"></div>
<script>
const $=i=>document.getElementById(i),F=["rises","merges","shrinks","stays","cannot_tell"],T=["1 Rises, first at this frame","2 Merges into a bigger bubble","3 Shrinks away","4 Stays until frame 30","5 Cannot tell"];
let D,L,ids,c=0,f=0,t0=0,timer=null,busy=false;const bits=s=>{const b=atob(s),o=new Uint8Array(b.length*8);for(let i=0;i<b.length;i++){const v=b.charCodeAt(i);for(let j=0;j<8;j++)o[i*8+j]=v>>(7-j)&1}return o};
function panel(cv,k){const g=cv.getContext("2d"),R=D.rows,C=D.cols,s=cv.width/C;g.fillStyle="#fff";g.fillRect(0,0,cv.width,cv.height);if(k<0)return;const v=D.clips[ids[c]].v,o=k*R*C;g.fillStyle="#111";
 for(let r=0;r<R;r++)for(let q=0;q<C;q++)if(v[o+r*C+q])g.fillRect(q*s,(R-1-r)*s,s+.5,s+.5);
 if(k==0){const m=D.clips[ids[c]].t,w=Math.max(1,s/3);g.fillStyle="#ff8a1f";const at=(r,q)=>r>=0&&r<R&&q>=0&&q<C&&m[r*C+q];for(let r=0;r<R;r++)for(let q=0;q<C;q++)if(at(r,q)){const x=q*s,y=(R-1-r)*s;
  if(!at(r+1,q))g.fillRect(x,y,s,w);if(!at(r-1,q))g.fillRect(x,y+s-w,s,w);if(!at(r,q-1))g.fillRect(x,y,w,s);if(!at(r,q+1))g.fillRect(x+s-w,y,w,s)}}
 g.strokeStyle="#2f7de1";g.setLineDash([6,5]);g.beginPath();const y=(R-8.5)*s;g.moveTo(0,y);g.lineTo(cv.width,y);g.stroke();g.setLineDash([])}
function draw(){const id=ids[c],a=L[id];$("title").textContent=`Clip ${c+1} of ${ids.length}`;$("prog").textContent=`${Object.keys(L).length} answered`+(a?` · this one: ${a.fate}${a.frame?` at frame ${a.frame}`:""}`:"");
 $("pc").textContent=f?`Frame ${f-1}`:"";$("cc").textContent=`Frame ${f}`+(f==0?": follow the outlined bubble":f>30?" (only to check that a rise lasts)":"");panel($("prev"),f-1);panel($("cur"),f);
 [...$("strip").children].forEach((d,k)=>d.className=k==f?"on":"");[...$("ans").children].forEach((b,k)=>b.className=a&&F[k]==a.fate?"on":"")}
function go(n){stop();c=Math.max(0,Math.min(ids.length-1,n));f=0;t0=Date.now();const x=D.clips[ids[c]];if(!x.v){x.v=bits(x.frames);x.t=bits(x.target)}[...$("strip").children].forEach((d,k)=>panel(d.firstChild,k));draw()}
function stop(){clearInterval(timer);timer=null}function play(){if(timer)return stop();if(f>=33)f=0;timer=setInterval(()=>{if(f>=33)stop();else{f++;draw()}},140)}
async function answer(k){if(busy)return;if(k==0&&(f<1||f>30)){$("err").style.display="block";$("err").textContent="For Rises, first go to the frame (1 to 30) where it has risen.";return}
 busy=true;const id=ids[c],a={clip:id,fate:F[k],frame:k==0?f:null,seconds:(Date.now()-t0)/1000};try{const r=await fetch("/save",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(a)});if(!r.ok)throw Error(await r.text());
 $("err").style.display="none";L[id]=a;if(Object.keys(L).length==ids.length){draw();alert("All clips are answered and saved. Thank you!")}else go(c+1)}catch(e){$("err").style.display="block";$("err").textContent="NOT SAVED: "+e.message+". Is the viewer still running?"}busy=false}
T.forEach((x,k)=>{const b=document.createElement("button");b.textContent=x;b.onclick=()=>{b.blur();answer(k)};$("ans").append(b)});$("back").onclick=e=>{e.target.blur();go(c-1)};
onkeydown=e=>{if(e.metaKey||e.ctrlKey||e.altKey)return;if(e.key=="ArrowRight"){stop();f=Math.min(33,f+1)}else if(e.key=="ArrowLeft"){stop();f=Math.max(0,f-1)}else if(e.key==" ")play();else if("12345".includes(e.key)&&!e.repeat)answer(+e.key-1);else return;e.preventDefault();draw()};
Promise.all([fetch("/clips").then(r=>r.json()),fetch("/labels").then(r=>r.json())]).then(([d,l])=>{D=d;L=l;ids=Object.keys(d.clips).sort();for(let k=0;k<d.n;k++){const e=document.createElement("div"),v=document.createElement("canvas");v.width=128;v.height=96;e.append(v,String(k));e.onclick=()=>{stop();f=k;draw()};$("strip").append(e)}
 if(!Object.keys(L).length)$("help").open=true;const n=ids.findIndex(i=>!L[i]);go(n<0?0:n)});
</script>"""

if __name__ == "__main__":
    print(f"{len(CLIPS)} clips, {len(load())} answered. Open http://localhost:{port} (Ctrl+C stops it; every answer is already saved)", flush=True); ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
