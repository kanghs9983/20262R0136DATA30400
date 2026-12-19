"""Generate paper-ready figures and tables from verified, aggregate evidence."""
from pathlib import Path
import csv
import re
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import PercentFormatter

ROOT=Path(__file__).resolve().parents[1]
T=ROOT/"tables"
F=ROOT/"figures"
F.mkdir(exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"svg.fonttype":"none","pdf.fonttype":42,
                     "axes.spines.top":False,"axes.spines.right":False,"figure.dpi":140})
COLORS=("#174f7e","#a64d2a","#467766")


def save(fig, name):
    for suffix in ("svg","pdf"):
        path=F/f"{name}.{suffix}"
        fig.savefig(path,bbox_inches="tight",facecolor="white")
        if suffix=="svg":
            svg=path.read_text(encoding="utf-8")
            path.write_text("\n".join(x.rstrip() for x in svg.splitlines())+"\n",encoding="utf-8")
    plt.close(fig)


def read(name):
    with (T/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def write(path, columns, records):
    with (T/path).open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(columns)
        writer.writerows(records)


def fmt(x):
    if x=="N/A":return x
    return f"{float(x):.5f}"


def version(e):
    sources=list(csv.DictReader((ROOT/"experiment_master.csv").open(encoding="utf-8-sig")))
    by_key={x["Version"]:x for x in sources}
    d=by_key.get(e,{})
    vals=[d.get(k,"N/A").split(";")[0].strip() for k in ("Local Main Recall@10","Local Alt Recall@10","Kaggle Public Recall@10")]
    if e=="v649_leaf384_mean":
        stages=read("stage_recall.csv")
        vals[:2]=[next(r["recall"] for r in stages if r["stage"]=="Mean final" and r["split"]==s) for s in ("main","alternate")]
    prior={"v04":("0.68275","N/A"),"v21":("0.76375","0.75650"),"v24":("0.78975","0.79475")}
    if e in prior: vals[:2]=prior[e]
    if e=="v33":
        aliases=[q for q in sources if q["Version"]=="indexed_phrases_plus_c02_transfer" and q["Local Main Recall@10"] not in ("N/A","")]
        match=next((q for q in aliases if q["Local Main Recall@10"]=="0.8095" and q["Local Alt Recall@10"]=="0.805"),None)
        if match:vals[:2]=["0.8095","0.805"]
    return [fmt(v) for v in vals]


def framework():
    fig,ax=plt.subplots(figsize=(7.25,4.05))
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis("off")

    def node(x,y,w,h,line,accent=False):
        box=FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.008,rounding_size=0.013",
                           facecolor="#e8f2f7" if not accent else "#dceee5",edgecolor=COLORS[0],linewidth=.8)
        ax.add_patch(box)
        ax.text(x+w/2,y+h/2,line,ha="center",va="center",size=9)

    def arrow(x,y,x2,y2):
        ax.annotate("",(x2,y2),(x,y),arrowprops={"arrowstyle":"-|>","color":"#526978","lw":.9})

    node(.04,.86,.40,.1,"Five reviews per query")
    node(.56,.86,.40,.1,"50,000-product catalog")
    node(.30,.69,.40,.095,"Field-aware preprocessing")
    arrow(.24,.86,.40,.785);arrow(.76,.86,.60,.785)
    for x,label in zip((.04,.28,.52,.76),("Catalog\n196 bids","Reference NN\n32 bids","Reference tree\n32 bids","Broad search\n40 bids")):
        node(x,.51,.20,.105,label)
        arrow(.5,.69,x+.10,.615)
        arrow(x+.10,.51,.50,.445)
    node(.27,.355,.46,.09,"Deduplicated 300-item candidate pool",True)
    arrow(.50,.355,.175,.305)
    node(.03,.21,.29,.095,"Candidate features\nand listwise ranking")
    node(.355,.21,.29,.095,"10-round competition\nv649 protected slate")
    node(.68,.21,.29,.095,"Cold-item refinement\nlong E5 dual-head mean",True)
    arrow(.32,.256,.355,.256);arrow(.645,.256,.68,.256)
    arrow(.825,.21,.50,.142)
    node(.315,.045,.37,.097,"Ten distinct product IDs",True)
    save(fig,"figure_01_framework")


def stage_charts():
    stages=read("stage_recall.csv")
    names=["Pre-competition","Post-competition","v649 final","Mean final"]
    fig,ax=plt.subplots(figsize=(6.5,2.8))
    for s,c,name in zip(("main","alternate"),COLORS,("Main","Alternate")):
        y=[float(next(row["recall"] for row in stages if row["split"]==s and row["stage"]==st)) for st in names]
        ax.plot(range(4),y,marker="o",label=name,color=c,lw=2)
    ax.set_xticks(range(4),["Before\ncompetition","After\ncompetition","Original\nv649","Dual-head\nmean"])
    ax.set(ylabel="Local Recall@10",ylim=(.829,.873))
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=1))
    ax.grid(axis="y",alpha=.3);ax.legend(frameon=False,ncols=2,loc="upper left")
    save(fig,"figure_02_stages")
    errors=[r for r in read("stage_errors.csv") if r["stage"]=="Mean final"]
    fig,ax=plt.subplots(figsize=(5.7,2.7))
    pos=np.arange(2)
    c1=[int(r["miss_within_pool"]) for r in errors]
    c2=[int(r["misses_outside_pool"]) for r in errors]
    ax.barh(pos,c1,color=COLORS[0],label="Miss inside 300")
    ax.barh(pos,c2,left=c1,color=COLORS[1],label="Miss outside 300")
    for i,(a,b) in enumerate(zip(c1,c2)):
        ax.text(a/2,i,str(a),ha="center",va="center",color="white")
        ax.text(a+b/2,i,str(b),ha="center",va="center",color="white")
    ax.set(yticks=pos,yticklabels=["Main","Alternate"],xlabel="Failed queries out of 4,000")
    ax.invert_yaxis();ax.legend(frameon=False,ncols=2,loc="upper center",bbox_to_anchor=(.5,-.30))
    save(fig,"figure_03_error_decomposition")
    groups=read("reference_groups.csv")
    fig,ax=plt.subplots(figsize=(5.8,2.6))
    for idx,(group,c) in enumerate(zip(("reference","no reference"),COLORS)):
        scores=[float(next(r["recall"] for r in groups if r["stage"]=="Mean final" and r["split"]==s and r["group"]==group)) for s in ("main","alternate")]
        ax.bar(np.arange(2)+.3*idx,scores,width=.28,color=c,label=group.title())
    ax.set(xticks=np.arange(2)+.15,xticklabels=["Main","Alternate"],ylabel="Local Recall@10",ylim=(0,1))
    ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend(frameon=False,loc="lower center",ncols=2)
    save(fig,"figure_04_reference")


def rank_bins():
    rows=read("rank_cumulative.csv")
    rank=[]
    cuts=[0,1,5,10,20,50,100,300]
    labels=["1","2-5","6-10","11-20","21-50","51-100","101-300","Outside"]
    for s in ("main","alternate"):
        for st in ("Pre-competition","Post-competition"):
            rec={int(r["cutoff"]):int(r["count"]) for r in rows if r["split"]==s and r["stage"]==st}
            values=[0,*[rec[k] for k in cuts[1:]],4000]
            rank.extend((s,st,k,v) for k,v in zip(labels,np.diff(values)))
    write("rank_bins.csv",["split","stage","rank_bin","count"],rank)
    fig,ax=plt.subplots(figsize=(7,2.6))
    width=.36
    for i,(s,c) in enumerate(zip(("main","alternate"),COLORS)):
        values=[v for split,st,_,v in rank if split==s and st=="Post-competition"]
        ax.bar(np.arange(len(labels))+i*width,values,width=width,color=c,label=s.title())
    ax.set_xticks(np.arange(len(labels))+width/2,labels)
    ax.set(ylabel="Queries",xlabel="Ground-truth rank after competition")
    ax.legend(frameon=False)
    save(fig,"figure_05_rank_bins")


def latex(text):
    e={"&":r"\&","%":r"\%","_":r"\_","#":r"\#","$":r"\$"}
    return "".join(e.get(x,x) for x in str(text))


def emit(index, caption, header, rows):
    slug=f"table_{index:02d}"
    write(slug+".csv",header,rows)
    esc=lambda q:str(q).replace("|",r"\|")
    md=f"## Table {index}. {caption}\n\n"+"| "+" | ".join(map(esc,header))+" |\n"
    md+="| "+" | ".join("---" for _ in header)+" |\n"
    md+="".join("| "+" | ".join(map(esc,row))+" |\n" for row in rows)
    col=r"{\columnwidth}"
    placement="l"+"X"+"r"*max(len(header)-2,0)
    tex="\\begin{table}[t]\n\\caption{"+latex(caption)+"}\n\\label{tab:data304-"+str(index)+"}\n"
    tex+="\\small\\begin{tabularx}"+col+"{"+placement+"}\n\\toprule\n"
    tex+=" & ".join(map(latex,header))+" \\\\\n\\midrule\n"
    tex+="".join(" & ".join(map(latex,row))+" \\\\\n" for row in rows)
    tex+="\\bottomrule\n\\end{tabularx}\n\\end{table}\n"
    (T/(slug+".md")).write_text(md,encoding="utf-8")
    (T/(slug+".tex")).write_text(tex,encoding="utf-8")


def paper_tables():
    baseline=read("baseline_results.csv")
    emit(1,"Official Baseline Comparison",["Method","Local R@10","Kaggle Public R@10","Hits/4000"],
         [(r["method"],r["local_recall_at_10"],r["kaggle_public_recall_at_10"],r["hits"]) for r in baseline])
    versions=["v04","v21","v24","v30","v33","v379_early","v401_overlap","v522_odds","v586_buyer","v649_protected_origin","v685_probability","v788_disputed_seats","v808_without_density","v649_leaf384_mean","v649_mean_recalibrated"]
    names=["Stacked lexical/dense","Metadata turn","Cutoff and vote timing","Top-5-trained reranking","Reference phrase","Early hybrid","Overlap refinement","Odds refinement","Buyer evidence","Protected origin","Probability pilot","Disputed seats","Without density","Long dual-head mean","Scale recalibration"]
    data=[(key,name,*version(key)) for key,name in zip(versions,names)]
    emit(2,"Main Experimental Results",["Version","Method","Local Main","Local Alt","Kaggle Public"],data)
    emit(3,"Performance Improvement by Major Component",["Comparison","Change","Main","Alt","Public"],
         [("v18 to v21","Joint metadata and retrieval changes","N/A","N/A","+0.06838"),
          ("Pre to post competition","10 rounds","+.00325","+.00425","N/A"),
          ("Post competition to v649","Combined refinement","+.02750","+.01825","N/A"),
          ("v649 to C157 mean","Dual-head cold support","+.00000","+.00150","+.00222")])
    paired=read("paired_comparisons.csv")
    emit(4,"Ablation Study",["Route","Controlled comparison","New","Lost","Net"],
         [(r["split"].title(),r["before"]+" to "+r["after"],r["new"],r["lost"],r["net"]) for r in paired if r["after"]!="Mean final" or r["before"]=="v649 final"]+
         [("Historical Main","v21 text-only to date features","N/A","N/A","+176"),
          ("Historical Main","v21 dates to full metadata","N/A","N/A","+25")])
    emit(5,"Local Validation vs. Kaggle Public",["Version","Method","Local Main","Local Alt","Kaggle Public"],
         [x for x in data if x[2]!="N/A" and x[4]!="N/A"])
    emit(6,"Computational Cost and Efficiency",["Run","Scope","Wall s","Peak MiB"],
         [(r["method"],"Local baseline",r["validation_seconds"],"N/A") for r in baseline]+[
          ("C143 seller","Local GPU fitting","402.6","1598"),("C148 seller","Local GPU fitting","123.6","1991")])
    emit(7,"Failed but Informative Experiments",["Experiment","Finding","Local Main","Local Alt","Kaggle Public"],
         [("v38","31 outside-pool recoveries; slot replacement reduced oracle","N/A","N/A","N/A"),
          ("v788","Strong exposed local; weaker Public","0.87500","0.86550","0.85678"),
          ("v685","One historical route improved","0.87100","0.85625","N/A"),
          ("C161","Calibration did not add hits","0.86725","0.86050","N/A")])
    fig,ax=plt.subplots(figsize=(6.8,3))
    milestones=[r for r in data if r[4]!="N/A" and r[0]!="v788_disputed_seats"]
    ax.plot(range(len(milestones)),[float(r[4]) for r in milestones],"-o",color=COLORS[0],label="Kaggle Public")
    for i,key in enumerate((2,3)):
        y=[float(r[key]) if r[key]!="N/A" and r[0] not in ("v04","v21","v24") else np.nan for r in milestones]
        ax.plot(range(len(milestones)),y,"--o",color=COLORS[i+1] if i==0 else COLORS[2],label=("Local Main","Local Alternate")[i])
    ax.set_xticks(range(len(milestones)),[r[0].split("_")[0] if r[0]!="v649_leaf384_mean" else "Mean" for r in milestones],rotation=28)
    ax.set(ylabel="Recall@10",ylim=(.70,.885))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False,ncols=3,loc="lower right")
    save(fig,"figure_06_milestones")


if __name__=="__main__":
    framework()
    stage_charts()
    rank_bins()
    paper_tables()
