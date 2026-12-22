"""Build and serve a local aggregate-only research dashboard, with no external services."""
import argparse
import html
import json
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

def esc(x): return html.escape(str(x),quote=True)
def fmt(x):
    if x is None:return "—"
    if isinstance(x,float): return f"{x:.3f}"
    return esc(x)
def table(rows,fields):
    heads="".join(f"<th>{esc(label)}</th>" for _,label in fields)
    body="".join("<tr>"+"".join(f"<td>{fmt(r.get(k))}</td>" for k,_ in fields)+"</tr>" for r in rows)
    return f'<div class="table"><table><thead><tr>{heads}</tr></thead><tbody>{body or "<tr><td>No report available</td></tr>"}</tbody></table></div>'
def bar(label,val):
    if val is None:return ""
    width=max(0,min(100,float(val)*100))
    return f'<div class="barrow"><span>{esc(label)}</span><div class="track"><div style="width:{width:.1f}%"></div></div><b>{fmt(val)}</b></div>'
def load(p):return json.loads(Path(p).read_text()) if p else {}
def build(metrics,artifact,out,stress=None,diagnostics=None,baseline=None):
    m,a,s,d=load(metrics),load(artifact),load(stress),load(diagnostics)
    from .modeling.core import digest
    stamp=digest(artifact)
    for data in [m,s,d]:
        if data and data.get("artifact_sha256")!=stamp:raise ValueError("Aggregate report belongs to another artifact")
    root=Path(out); root.mkdir(parents=True,exist_ok=False)
    overall=m.get("overall",{}); sites=m.get("sites",[]); history=a.get("history",[])
    fields=[("site","Site"),("n","Patients"),("auroc","AUROC"),("auprc","AUPRC"),("brier","Brier"),("ece_10","ECE"),("calibration_slope","Cal. slope"),("status","Status")]
    cards="".join(f'<div class="stat"><small>{esc(label)}</small><strong>{fmt(overall.get(key))}</strong></div>' for key,label in [("n","Evaluated cohort"),("auroc","AUROC"),("auprc","AUPRC"),("brier","Brier score")])
    overview=cards+f'<div class="panel"><h2>Independent-site AUROC</h2>{"".join(bar(x.get("site"),x.get("auroc")) for x in sites) or "<p>Insufficient data for site discrimination.</p>"}</div>'+table(sites,fields)
    if baseline:
        b=load(baseline)
        if any(b.get(k)!=m.get(k) for k in ["study","evaluation_source","evaluation_labels_sha256"]):
            raise ValueError("Comparator must use the same evaluation labels")
        overview+='<div class="panel"><h2>Prespecified comparator</h2>'+table([{"model":"Locked model",**overall},{"model":"Baseline",**b.get("overall",{})}],[("model","Model"),("auroc","AUROC"),("auprc","AUPRC"),("brier","Brier"),("ece_10","ECE")])+'</div>'
    ci=overall.get("bootstrap_95_ci",{})
    overview+=f'<div class="panel"><h2>Uncertainty and calibration</h2>{table([{"metric":k,"low":v[0],"high":v[1]} for k,v in ci.items()],[("metric","Metric"),("low","95% lower"),("high","95% upper")])}{table(overall.get("calibration_bins",[]),[("bin","Bin"),("n","N"),("mean_predicted","Mean predicted"),("observed_rate","Observed rate")])}</div>'
    pool=[]
    for perm in m.get("progressive_pools",[]):
        for stage in perm.get("stages",[]):
            pool.append({"permutation":perm.get("permutation"),"size":len(stage.get("sites",[])), "sites":", ".join(stage.get("sites",[])),
                         **stage.get("metrics",{}),"delta_auroc":stage.get("change_vs_initial_pool",{}).get("auroc")})
    pooling=table(pool,[("permutation","Order"),("size","Sites"),("sites","Site set"),("auroc","AUROC"),("brier","Brier"),("delta_auroc","Δ AUROC vs initial")])
    group=table(m.get("subgroups",[]),[("field","Attribute"),("group","Group")]+fields[1:])
    sensitivity=table([{"scenario":i.get("scenario"),"change":i.get("mean_absolute_prediction_change"),**i.get("metrics",{})} for i in s.get("scenarios",[])],[("scenario","Scenario"),("change","Mean absolute change"),("auroc","AUROC"),("brier","Brier"),("ece_10","ECE")])
    sensitivity+= '<h2>Aggregate feature drift and sensitivity</h2>'+table(d.get("features",[]),[("feature","Feature"),("train_missing","Train missing"),("evaluation_missing","Eval missing"),("mean_shift_train_sd","Mean shift (train SD)"),("mean_absolute_probability_change","Prediction sensitivity")])
    meta=table([{"key":k,"value":a.get(k)} for k in ["study","model","source","seed","n_train","n_validation","n_calibration","world_size","parameters"]],[("key","Setting"),("value","Value")])
    meta+='<h2>Training history</h2>'+table(history,[("epoch","Epoch"),("training_loss","Train loss"),("validation_brier","Validation Brier"),("worst_site_brier","Worst site Brier"),("selection_objective","Selection criterion")])
    sections=[("overview","Overview",overview),("pools","Progressive pools",pooling),("groups","Subgroups",group),("stress","Robustness",sensitivity),("training","Training & provenance",meta)]
    nav="".join(f'<button type="button" data-tab="{i}" aria-selected="{str(i=="overview").lower()}">{esc(l)}</button>' for i,l,_ in sections)
    panels="".join(f'<section id="{i}" {"hidden" if i!="overview" else ""}><h1>{esc(l)}</h1>{content}</section>' for i,l,content in sections)
    page='''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RWE Research Console</title><style>
:root{color-scheme:dark;font-family:Inter,system-ui,sans-serif;background:#0b1424;color:#e5edf8}
*{box-sizing:border-box}body{margin:0}header{display:flex;align-items:center;justify-content:space-between;padding:20px 32px;background:#111f34;border-bottom:1px solid #263750;gap:16px}
header strong{font-size:20px}header span{font-size:13px;color:#9eb1c9}.layout{display:grid;grid-template-columns:225px 1fr;min-height:90vh}nav{padding:24px 12px;background:#111f34;display:flex;flex-direction:column;gap:8px}
button{background:transparent;color:#b6c6db;border:0;padding:12px;text-align:left;border-radius:8px;font:inherit;cursor:pointer}button[aria-selected=true]{background:#22415a;color:#70e1d5}main{padding:32px;min-width:0}
h1{margin-top:0;font-size:27px}h2{font-size:17px;margin:22px 0 12px}.stat{display:inline-flex;flex-direction:column;gap:9px;background:#14253a;border:1px solid #293e58;border-radius:12px;padding:18px;margin:0 10px 14px 0;min-width:160px}
.stat small{color:#a4b7cd}.stat strong{font-size:29px;font-variant-numeric:tabular-nums}.panel{background:#14253a;padding:20px;border:1px solid #293e58;border-radius:12px;margin:16px 0}.barrow{display:flex;align-items:center;gap:12px;margin:15px 0}.barrow span{min-width:85px}.track{background:#28394d;border-radius:5px;flex:1;height:12px;overflow:hidden}.track div{height:100%;background:#41c5b7}.barrow b{width:60px}
.table{overflow:auto;margin:12px 0 20px;border:1px solid #293e58;border-radius:10px}table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px}th,td{text-align:left;padding:12px;border-bottom:1px solid #293e58}th{background:#1b3049;color:#b6c6db}tr:hover{background:#172a40}
.notice{border-left:3px solid #e2b55b;background:#262738;padding:12px 16px;margin-bottom:24px;color:#e6cf9d;font-size:14px}.hash{font:12px monospace;overflow-wrap:anywhere;color:#8ba0b9}
@media(max-width:760px){.layout{grid-template-columns:1fr}nav{flex-direction:row;overflow:auto}main{padding:20px}header{padding:16px;flex-wrap:wrap}}
</style></head><body>'''
    page+=f'<header><strong>RWE Research Console</strong><span>{esc(m.get("study"))} · {esc(m.get("evaluation_source"))} · locked model</span></header><div class="layout"><nav>{nav}</nav><main><div class="notice">Research evaluation only. Synthetic data are not clinical evidence. Do not export reports from restricted environments without disclosure review.</div>{panels}<p class="hash">Artifact SHA-256: {esc(stamp)}</p></main></div>'
    page+='''<script>document.querySelectorAll("[data-tab]").forEach(b=>b.onclick=()=>{document.querySelectorAll("[data-tab]").forEach(x=>x.setAttribute("aria-selected",String(x===b)));document.querySelectorAll("main section").forEach(x=>x.hidden=x.id!==b.dataset.tab)})</script></body></html>'''
    (root/"index.html").write_text(page,encoding="utf-8")
    return root/"index.html"

def serve(directory,port):
    page=(Path(directory)/"index.html").read_bytes()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in ["/","/index.html"]:self.send_error(404);return
            self.send_response(200);self.send_header("Content-Type","text/html; charset=utf-8")
            self.send_header("Content-Length",str(len(page)));self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("Cache-Control","no-store");self.end_headers();self.wfile.write(page)
    server=ThreadingHTTPServer(("127.0.0.1",port),Handler)
    print(f"Research dashboard: http://127.0.0.1:{port}",flush=True)
    server.serve_forever()
def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="cmd",required=True)
    b=sub.add_parser("build")
    for i in ["metrics","artifact","out"]:b.add_argument("--"+i,required=True)
    b.add_argument("--stress"); b.add_argument("--diagnostics"); b.add_argument("--baseline")
    s=sub.add_parser("serve");s.add_argument("--directory",required=True);s.add_argument("--port",type=int,default=8501)
    a=p.parse_args()
    if a.cmd=="build":print(build(a.metrics,a.artifact,a.out,a.stress,a.diagnostics,a.baseline))
    else:serve(a.directory,a.port)
if __name__=="__main__":main()
