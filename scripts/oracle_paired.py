# Paired T-A / T-B comparison (model minus simulation per event, bootstrap over events) from the raw rows. Run after unpacking oracle_results.tar:
#   cd results/oracle && python ../../scripts/oracle_paired.py > paired.txt
import torch, numpy as np
runs=[torch.load(f"oracle/raw_s{s}.pt",weights_only=False) for s in (0,1,2)]
rng=np.random.default_rng(0)
for t in (97,107):
    for test,keys in (("A",("pinch10","rise30")),("B",("climb30","rise30","fallback10","speed"))):
        per={}; miss=[0,0]
        for k,r in enumerate(runs):
            for q in r["rows"]:
                if q["twall"]!=t or q["test"]!=test: continue
                miss[0]+=q["sim"] is None; miss[1]+=q["model"] is None
                if q["sim"] and q["model"]: per.setdefault(q["event"],[]).append((q["sim"],q["model"],q["j"]))
        print(t,test,"events",len(per),"not found over 3 seeds sim/model",miss)
        for key in keys:
            S=np.array([float(v[0][0][key]) for v in per.values()]); M=np.array([np.mean([float(x[1][key]) for x in v]) for v in per.values()])
            ix=rng.integers(len(S),size=(4000,len(S))); d=(M-S)[ix].mean(1); ra=M[ix].mean(1)/S[ix].mean(1)
            seeds=[round(float(np.mean([float(v[i][1][key]) for v in per.values() if len(v)>i])),3) for i in range(3)]
            print(f"  {key:10s} sim {S.mean():.3f} model {M.mean():.3f} diff {(M-S).mean():+.3f} [{np.percentile(d,2.5):+.3f},{np.percentile(d,97.5):+.3f}] ratio {M.mean()/S.mean():.2f} [{np.percentile(ra,2.5):.2f},{np.percentile(ra,97.5):.2f}] seeds {seeds}")
        if test=="A":
            p=[(x[0],x[1]) for v in per.values() for x in v if x[1]["pinch10"]]; print("  rise30 given pinch10: model",round(np.mean([m["rise30"] for _,m in p]),3),"sim",round(np.mean([v[0][0]["rise30"] for v in per.values() if v[0][0]["pinch10"]]),3))
        for j in sorted({v[0][2] for v in per.values()}):
            g=[v for v in per.values() if v[0][2]==j]; k=keys[0]; print("   j",j,"n",len(g),k,"sim",round(np.mean([v[0][0][k] for v in g]),2),"model",round(np.mean([x[1][k] for v in g for x in v]),2), *(["fallback sim",round(np.mean([v[0][0]["fallback10"] for v in g]),2),"model",round(np.mean([x[1]["fallback10"] for v in g for x in v]),2)] if test=="B" else []))
