import json, collections
D="/data/ugrip2026/journal/data/"
def load(f):
    q=collections.Counter(); u=collections.defaultdict(set); slots=collections.Counter(); mx=0; allu=set()
    for l in open(D+f):
        r=json.loads(l); k=(r["task"],r["dataset"]); im=r["images"]; mx=max(mx,len(im))
        q[k]+=1; slots[k]+=len(im); u[k].update(im); allu.update(im)
    return q,u,slots,mx,allu
tq,tu,ts,tmx,tall=load("j26_train_mix.jsonl")
hq,hu,hs,hmx,hall=load("j26_holdout.jsonl")
print("max imgs/question train",tmx,"holdout",hmx)
out={}
for k in sorted(set(tq)|set(hq)):
    ov=len(tu[k]&hu[k])
    out["/".join(k)]=dict(train_q=tq[k],train_img=len(tu[k]),train_slots=ts[k],hold_q=hq[k],hold_img=len(hu[k]),hold_slots=hs[k],overlap=ov)
    print("/".join(k),out["/".join(k)])
print("TOTAL q",sum(tq.values()),sum(hq.values()),"sum-of-cells imgs",sum(len(v) for v in tu.values()),sum(len(v) for v in hu.values()),"dedup imgs",len(tall),len(hall),"train-holdout overlap",len(tall&hall))
json.dump(dict(cells=out,train_unique=len(tall),hold_unique=len(hall),cross_overlap=len(tall&hall)),open("/tmp/img_counts.json","w"))
