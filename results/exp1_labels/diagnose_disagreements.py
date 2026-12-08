import sys,csv,json,collections,numpy as np
from PIL import Image,ImageDraw
sys.path.insert(0,"scripts"); import detect_departures as dd
S="results/exp1_labels"
L=[46,588,1130,1672,2215];B=[226,437,648,860,1071,1283]
key=json.load(open("results/exp1_labels/answer_key.json")); lab=collections.defaultdict(set)
for r in csv.DictReader(open("results/exp1_labels/labels.csv")): lab[r["clip"]].add((int(r["frame"]),int(r["x"])))
def mask(c):
    a=np.asarray(Image.open(f"results/exp1_labels/clip_{c}.png").convert("RGB"))[...,0].astype(int)  # red channel: line reads as white
    g=np.asarray(Image.open(f"results/exp1_labels/clip_{c}.png").convert("RGB")).astype(int).max(2)
    out=np.zeros((30,48,512),bool)
    for k in range(30):
        ys=(B[k//5]-(np.arange(48)+.5)*3.2).round().astype(int); xs=(L[k%5]+(np.arange(336)+.5)*496/336).round().astype(int)
        out[k,:,88:424]=g[np.ix_(ys,xs)]<128
    return out
cnt=collections.defaultdict(collections.Counter); fps=[]
near=lambda e,l:abs(e[0]-l[0])<=3 and abs(e[1]-l[1])<=10
nrep=0;ntot=0
for c,i in key.items():
    D=i["detector_events"];Ls=sorted(lab[c]);P=sorted((abs(a[0]-b[0]),p,q) for p,a in enumerate(D) for q,b in enumerate(Ls) if near(a,b));u,v=set(),set()
    for _,p,q in P:
        if p not in u and q not in v:u.add(p);v.add(q)
    m=mask(c)
    def raw(area):
        dd.MIN_AREA=area; dt=dd.DEBOUNCE_TIME; dd.DEBOUNCE_TIME=-1; e=dd.find_departures(m,.1)[0]; dd.DEBOUNCE_TIME=dt; return e
    r200,r20=raw(200),raw(20)
    vis=[d for d in D if 88<=d[1]<424 and d[0]>0]; ntot+=len(vis); nrep+=sum(any(near(e,d) for e in r200) for d in vis)
    for q,l in enumerate(Ls):
        if q in v: continue
        why="debounced/matched elsewhere" if any(near(e,l) for e in r200) else "under 200 px" if any(near(e,l) for e in r20) else "no lift-off found by rule"
        cnt[i["kind"]][why]+=1; print("MISS",c,i["kind"],l,why,[e for e in r20 if abs(e[0]-l[0])<=5 and abs(e[1]-l[1])<=25])
    for p,d in enumerate(D):
        if p not in u:
            h = d[0]==0 or not 88<=d[1]<424
            print("EXTRA",c,i["kind"],d,"NOT VISIBLE" if h else ""); 
            if not h: fps.append((c,d))
print(dict(cnt)); print("PNG reproduction of visible events",nrep,ntot)
out=Image.new("RGB",(4*330+10,len(fps)*135),"white");g=ImageDraw.Draw(out)
for n,(c,(t,x)) in enumerate(fps):
    im=Image.open(f"results/exp1_labels/clip_{c}.png").convert("RGB")
    for j,k in enumerate(range(t-2,t+2)):
        if 0<=k<30:
            px=L[k%5]+(x-88)*496/336;p=im.crop((int(px-75),B[k//5]-56,int(px+75),B[k//5]+1)).resize((320,120),0);out.paste(p,(j*330,n*135+13));g.text((j*330,n*135),f"clip {c} f{k} x{x}"+(" <- event" if k==t else ""),fill="blue")
out.crop((0,0,1330,135*10)).save(S+"/fp1.png");out.crop((0,1350,1330,len(fps)*135)).save(S+"/fp2.png")
