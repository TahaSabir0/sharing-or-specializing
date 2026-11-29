import json,re,collections,sys
sys.path.insert(0,"code")
from report_regions import regions_of, split_findings
R={"cardiac":"cardiac","lung":"lung","medi":"mediastinum","bone":"bone"}
n=ok=extra=0
for l in open("iu_orig/iu_sentence_labels.tsv"):
  g,s=l.rstrip("\n").split("\t",1)
  if g=="NONE": continue
  p=regions_of(s.replace("XXXX","")); n+=1; ok+=R[g] in p; extra+=len([x for x in p if x!=R[g]])
print("sentences",n,"FLARE region found",round(ok/n,3),"extra regions per sentence",round(extra/n,3))
orig={}
for f in ["train","val","test"]:
  for l in open("iu_orig/"+f+".jsonl"):
    r=json.loads(l); orig[r["images"][0].split("/")[-2]]=r["response"]
REG={"cardiac":["cardiac","heart"],"lung":["lung","pulmonary"],"mediastinum":["mediastin"],"bone":["bone","osseous","skelet"]}
def region(q):
  for k,v in REG.items():
    if any(w in q.lower() for w in v): return k
st=collections.defaultdict(set)
for f in ["A","B","true_test"]:
  for l in open("/data/ugrip2026/splits/internal_splits_v2/"+f+".jsonl"):
    r=json.loads(l)
    if r["dataset"]!="IU_XRay": continue
    m=re.search(r"(CXR\d+_IM-\d+)",str(r["image"]))
    if m: st[m.group(1)].add(region(r["question"]))
ag=collections.Counter(); t=collections.Counter(); cnt=collections.Counter()
for k,F in st.items():
  if k not in orig: continue
  O=set(split_findings(orig[k].replace("XXXX","")))
  for g in REG: t[g]+=1; ag[g]+=(g in F)==(g in O); cnt[(g,"F")]+=g in F; cnt[(g,"O")]+=g in O
print("presence agreement",{g:round(ag[g]/t[g],3) for g in REG})
print("present FLARE vs ours",{g:(cnt[(g,"F")],cnt[(g,"O")]) for g in REG})
