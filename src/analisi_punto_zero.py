import sys, pandas as pd, numpy as np
from scipy.stats import wilcoxon

csv = sys.argv[1]
df = pd.read_csv(csv)
df["tech"] = np.where(df.model_name.str.startswith("few-"), "two-shot", "zero-shot")
df["model"] = df.model_name.str.replace(r"^few-", "", regex=True)
df["crash"] = df.exception_occurred.astype(str) == "True"
df["card"] = np.where(df.crash, 0.0, np.where(df.max_score > 0, df.score_rel / df.max_score, 1.0))
df["agg_icsoc"] = df[["f1_class", "f1_rel", "f1_attr_llm", "card"]].mean(axis=1)

order = ["gemma4-e4b", "qwen3.5-4b", "qwen3.5-9b", "gemma4-12b", "phi4-14b",
         "google-gemma-3-4b-it", "Qwen-Qwen3.5-4B", "microsoft-phi-4", "gpt-4o-mini"]

def sosym(g):
    w = lambda col, n: (g[col] * g[n]).sum() / g[n].sum() if g[n].sum() else np.nan
    cl = w("f1_class", "n_classes"); rel = w("f1_rel", "n_rel")
    card = g.score_rel.sum() / g.max_score.sum()
    at = w("f1_attr_llm", "n_attrs"); inh = w("f1_inh", "n_inh")
    return np.nanmean([cl, rel, card, at, inh])

rows = []
for (m, t), g in df.groupby(["model", "tech"]):
    ok = g[~g.crash]
    rows.append(dict(model=m, tech=t, n=len(g), crash=int(g.crash.sum()),
                     cls=g.f1_class.mean(), rel=g.f1_rel.mean(), card=g.card.mean(),
                     attr_naive=g.f1_attr_naive.mean(), attr_syn=g.f1_attr_syn.mean(), attr_llm=g.f1_attr_llm.mean(),
                     inh=g.f1_inh.mean(), icsoc=g.agg_icsoc.mean(), icsoc_ok=ok.agg_icsoc.mean(), sosym=sosym(g)))
r = pd.DataFrame(rows)
r["o"] = r.model.map({m: i for i, m in enumerate(order)})
r = r.sort_values(["tech", "o"]).drop(columns="o")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(r.round(3).to_string(index=False))

print("\n== crash (PlantUML non leggibile) per modello/tecnica ==")
print(df[df.crash].groupby(["model", "tech"]).size().to_string())

print("\n== Confronti appaiati (stessi casi), aggregato ICSOC, Wilcoxon ==")
pairs = [("qwen3.5-4b", "Qwen-Qwen3.5-4B"), ("phi4-14b", "microsoft-phi-4"), ("gemma4-e4b", "google-gemma-3-4b-it"),
         ("gemma4-12b", "gpt-4o-mini"), ("phi4-14b", "gpt-4o-mini"), ("qwen3.5-9b", "gpt-4o-mini"), ("gemma4-e4b", "gpt-4o-mini")]
for t in ["zero-shot", "two-shot"]:
    for a, b in pairs:
        A = df[(df.model == a) & (df.tech == t)].set_index("sub_folder_name").agg_icsoc
        B = df[(df.model == b) & (df.tech == t)].set_index("sub_folder_name").agg_icsoc
        common = A.index.intersection(B.index)
        d = A[common] - B[common]
        try:
            p = wilcoxon(A[common], B[common]).pvalue
        except ValueError:
            p = float("nan")
        print(f"{t:9s} {a:12s} vs {b:22s} n={len(common):2d}  {A[common].mean():.3f} vs {B[common].mean():.3f}  diff={d.mean():+.3f}  wins={int((d>0).sum())}/{int((d<0).sum())}  p={p:.4f}")

print("\n== Per caso: migliori e peggiori (media ICSOC sui 5 locali nuovi, zero-shot) ==")
new = df[df.model.isin(order[:5]) & (df.tech == "zero-shot")]
pc = new.groupby("sub_folder_name").agg_icsoc.mean().sort_values()
print(pc.head(6).round(3).to_string()); print("..."); print(pc.tail(6).round(3).to_string())

print("\n== Casi con possibile contaminazione (FitnessCompanyConan, Musicmatic) ==")
for c in ["FitnessCompanyConan", "Musicmatic"]:
    s = df[df.sub_folder_name == c].groupby(["model", "tech"]).agg_icsoc.mean()
    print(c, "media", round(s.mean(), 3), " vs media generale", round(df.agg_icsoc.mean(), 3))
