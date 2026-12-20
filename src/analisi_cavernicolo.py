import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

root = Path(__file__).parent / ".." / "dataset"
direct = pd.read_csv(root / "evaluation_results_2026_definitivo_12-12.csv")
cav = pd.read_csv(root / "evaluation_results_cavernicolo.csv")
MODELS = ["gemma4-12b", "gemma4-e4b", "phi4-14b", "qwen3.5-9b", "qwen3.5-4b", "gpt-4o-mini"]
PFX = {"": ("diretto", "zero-shot"), "few": ("diretto", "two-shot"),
       "cav": ("cav v0", "zero-shot"), "cavfew": ("cav v0", "two-shot"),
       "cav01": ("cav v0.1", "zero-shot"), "cavfew01": ("cav v0.1", "two-shot")}


def tag(df):
    out = []
    for mn in df.model_name:
        p, rest = (mn.split("-", 1) if mn.split("-", 1)[0] in PFX and mn.split("-", 1)[0] else ("", mn))
        out.append((*PFX[p], rest))
    df[["version", "tech", "model"]] = pd.DataFrame(out, index=df.index)
    return df


df = pd.concat([tag(direct), tag(cav)], ignore_index=True)
df = df[df.model.isin(MODELS)].copy()
df["crash"] = df.exception_occurred.astype(str) == "True"
df["card"] = np.where(df.crash, 0.0, np.where(df.max_score > 0, df.score_rel / df.max_score, 1.0))
df["icsoc"] = df[["f1_class", "f1_rel", "f1_attr_llm", "card"]].mean(axis=1)
VERS = ["diretto", "cav v0", "cav v0.1"]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)

print("== Aggregato ICSOC per modello, tecnica e versione (crash = 0 in tutto) ==")
t = df.pivot_table(index=["tech", "model"], columns="version", values="icsoc", aggfunc="mean")[VERS]
cr = df.pivot_table(index=["tech", "model"], columns="version", values="crash", aggfunc="sum")[VERS]
t["v0.1 - dir"] = t["cav v0.1"] - t["diretto"]; t["v0 - dir"] = t["cav v0"] - t["diretto"]
print(t.reindex(MODELS, level=1).round(3).to_string()); print("\ncrash:"); print(cr.reindex(MODELS, level=1).astype(int).to_string())

print("\n== Per categoria (media sui 6 modelli) ==")
cats = ["f1_class", "f1_rel", "card", "f1_attr_llm", "f1_attr_naive", "f1_inh", "icsoc"]
print(df.groupby(["tech", "version"])[cats].mean().round(3).to_string())

print("\n== Per categoria e modello, zero-shot e two-shot ==")
for tech in ["zero-shot", "two-shot"]:
    print("--", tech)
    print(df[df.tech == tech].pivot_table(index="model", columns="version", values=["f1_class", "f1_rel", "card", "f1_attr_llm", "f1_inh"], aggfunc="mean")
          .reindex(MODELS).round(2).to_string())

print("\n== Confronti appaiati (stessi casi), Wilcoxon; Bonferroni su tutti i confronti di questa tabella ==")
rows = []
for tech in ["zero-shot", "two-shot"]:
    for m in MODELS + ["TUTTI"]:
        for a, b in [("cav v0.1", "diretto"), ("cav v0", "diretto"), ("cav v0.1", "cav v0")]:
            sel = df[(df.tech == tech) & ((df.model == m) if m != "TUTTI" else True)]
            A = sel[sel.version == a].set_index(["model", "sub_folder_name"]).icsoc
            B = sel[sel.version == b].set_index(["model", "sub_folder_name"]).icsoc
            c = A.index.intersection(B.index); d = A[c] - B[c]
            try:
                p = wilcoxon(A[c], B[c]).pvalue
            except ValueError:
                p = float("nan")
            rows.append(dict(tech=tech, model=m, conf=f"{a} vs {b}", n=len(c), A=A[c].mean(), B=B[c].mean(),
                             diff=d.mean(), vince=int((d > 0).sum()), perde=int((d < 0).sum()), p=p))
r = pd.DataFrame(rows)
k = len(r[r.model != "TUTTI"])
r["sig_bonf"] = r.p < 0.05 / k
print(f"(soglia di Bonferroni 0,05/{k} = {0.05 / k:.4f})")
print(r.round(4).to_string(index=False))

print("\n== Casi in cui il cavernicolo v0.1 cambia di più rispetto al diretto (media sui 6 modelli, zero-shot) ==")
z = df[df.tech == "zero-shot"].pivot_table(index="sub_folder_name", columns="version", values="icsoc", aggfunc="mean")
z["diff"] = z["cav v0.1"] - z["diretto"]
print(z.sort_values("diff").round(3).head(6).to_string()); print("..."); print(z.sort_values("diff").round(3).tail(6).to_string())

print("\n== Numero di classi e relazioni previste rispetto al gold (media per caso) ==")
df["pred_cls_ratio"] = df.n_pred_class / df.n_classes
df["pred_rel_ratio"] = df.n_pred_rel / df.n_rel.replace(0, np.nan)
print(df[~df.crash].groupby(["tech", "version"])[["pred_cls_ratio", "pred_rel_ratio", "precision_class", "recall_class", "precision_rel", "recall_rel"]].mean().round(3).to_string())
