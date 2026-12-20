from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

here = Path(__file__).parent
root = here / ".." / "dataset"
MODELS = ["gemma4-12b", "gemma4-e4b", "phi4-14b", "qwen3.5-9b", "qwen3.5-4b", "gpt-4o-mini"]
FILE = {m: m.replace("-", "_", 1) if m.startswith(("gemma4-", "phi4-", "qwen3.5-")) else m for m in MODELS}
FROM_FILE = {v: k for k, v in FILE.items()}
PFX = {"": ("diretto", "zero-shot"), "few": ("diretto", "two-shot"),
       "cav01": ("v0.1", "zero-shot"), "cavfew01": ("v0.1", "two-shot"),
       "cav02": ("v0.2", "zero-shot"), "cavfew02": ("v0.2", "two-shot"),
       "cav1nc": ("v1nc*", "zero-shot"), "cavfew1nc": ("v1nc*", "two-shot"),
       "cav1": ("v1", "zero-shot"), "cavfew1": ("v1", "two-shot")}
VERS = ["diretto", "v0.1", "v0.2", "v1nc", "v1"]


def tag(df):
    out = []
    for mn in df.model_name:
        head = mn.split("-", 1)[0]
        p, rest = (head, mn.split("-", 1)[1]) if head in PFX and head else ("", mn)
        out.append((*PFX[p], rest))
    df[["version", "tech", "model"]] = pd.DataFrame(out, index=df.index)
    return df


PFX.update({"cav1r": ("v1r*", "zero-shot"), "cavfew1r": ("v1r*", "two-shot")})
frames = [tag(pd.read_csv(root / "evaluation_results_2026_definitivo_12-12.csv")),
          tag(pd.read_csv(root / "evaluation_results_cavernicolo.csv")),
          tag(pd.read_csv(root / "evaluation_results_cavernicolo_v1.csv"))]
V1R = root / "evaluation_results_cavernicolo_v1r.csv"
if V1R.exists():
    frames.append(tag(pd.read_csv(V1R)))
df = pd.concat(frames, ignore_index=True)
df = df[df.model.isin(MODELS) & df.version.isin(VERS + ["v1nc*", "v1r*"])].copy()
df["crash"] = df.exception_occurred.astype(str) == "True"
df["card"] = np.where(df.crash, 0.0, np.where(df.max_score > 0, df.score_rel / df.max_score, 1.0))
df["icsoc"] = df[["f1_class", "f1_rel", "f1_attr_llm", "card"]].mean(axis=1)

COLS = ["f1_class", "f1_rel", "f1_attr_llm", "card", "icsoc", "f1_inh", "n_pred_rel", "precision_rel", "recall_rel", "crash"]
K = ["tech", "model", "sub_folder_name"]
r_ = df[df.version == "v1r*"].set_index(K)
chg = pd.read_csv(here / ".." / "run_logs" / "cavernicolo_v1r_changes.csv") if V1R.exists() else None
old_v1 = df[df.version == "v1"].copy(); old_v1["version"] = "v1 vecchia"
if V1R.exists():
    n_exp = len(chg)
    print(f"[lettura v0.2.1] {len(r_)} file riletti e valutati (attesi {n_exp}): sostituiscono i result_cav1_* corrispondenti\n")
    v1 = df[df.version == "v1"].copy()
    keys = list(zip(v1.tech, v1.model, v1.sub_folder_name))
    for col in COLS:
        v1[col] = [r_.loc[k, col] if k in r_.index else v for k, v in zip(keys, v1[col])]
    df = pd.concat([df[df.version != "v1"], v1], ignore_index=True)
    import sys as _s
    _s.path.insert(0, str(here)); import cavernicolo_v02 as _V2
    spurious = set()
    for (tch, mdl, case) in df[df.version == "v1nc*"].set_index(K).index:
        pre = "cav1" if tch == "zero-shot" else "cavfew1"
        _, _, used, _, info = _V2.parse_cav_v02((root / case / f"cavraw_{pre}_{FILE[mdl]}.txt").read_text(encoding="utf-8"))
        still = info["relations"] == 0 or (not info["has_end"] and used.get("S5_duplicates", 0) == 0)
        if not still:
            spurious.add((tch, mdl, case))
    print(f"[lettura v0.2.1] completamenti: {len(df[df.version == 'v1nc*'])} nel giro, {len(spurious)} dovuti all'errore, "
          f"{len(df[df.version == 'v1nc*']) - len(spurious)} veri\n")
else:
    print("[ATTENZIONE] evaluation_results_cavernicolo_v1r.csv non c'è ancora: v1 e v1nc usano la lettura v0.2,\n"
          "             che in 38 risposte perde le relazioni (vedi EVOLUZIONE_CAVERNICOLO.md §9).\n")
    spurious = set()
v1 = df[df.version == "v1"]
nc = df[df.version == "v1nc*"].set_index(K)
nc = nc[[k not in spurious for k in nc.index]]
v1nc = v1.copy(); v1nc["version"] = "v1nc"
key = list(zip(v1nc.tech, v1nc.model, v1nc.sub_folder_name))
v1nc["continued"] = [k in nc.index for k in key]
for col in ["f1_class", "f1_rel", "f1_attr_llm", "card", "icsoc", "f1_inh", "n_pred_rel", "precision_rel", "recall_rel", "crash"]:
    v1nc[col] = [nc.loc[k, col] if k in nc.index else v for k, v in zip(key, v1nc[col])]
df = pd.concat([df[~df.version.isin(["v1nc*", "v1r*"])], v1nc], ignore_index=True)
cont_keys = set(nc.index)
df["continued"] = [(t, m, c) in cont_keys for t, m, c in zip(df.tech, df.model, df.sub_folder_name)]

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
P = lambda *a: print(*a)

P("== Aggregato ICSOC per modello, tecnica e versione ==")
t = df.pivot_table(index=["tech", "model"], columns="version", values="icsoc", aggfunc="mean")[VERS]
t["v1 - dir"] = t["v1"] - t["diretto"]; t["v1 - v0.2"] = t["v1"] - t["v0.2"]
P(t.reindex(MODELS, level=1).round(3).to_string())
P("\nmedia dei 6 modelli:"); P(df.groupby(["tech", "version"]).icsoc.mean().unstack()[VERS].round(3).to_string())
P("\ncrash:"); P(df.groupby(["tech", "version"]).crash.sum().unstack()[VERS].astype(int).to_string())

if V1R.exists():
    o = old_v1.set_index(K).icsoc; n_ = df[df.version == "v1"].set_index(K).icsoc
    P("\nv1 con la lettura vecchia (errata) contro la corretta, media dei 6 modelli:")
    P(pd.DataFrame({"v1 vecchia": o.groupby(level=0).mean(), "v1 corretta": n_.groupby(level=0).mean()}).round(3).to_string())
    P("per modello:"); P(pd.DataFrame({"v1 vecchia": o.groupby(level=[0, 1]).mean(), "v1 corretta": n_.groupby(level=[0, 1]).mean()}).round(3).to_string())

P("\n== Per categoria (media sui 6 modelli) ==")
cats = ["f1_class", "f1_rel", "precision_rel", "recall_rel", "card", "f1_attr_llm", "f1_inh", "icsoc"]
P(df.groupby(["tech", "version"])[cats].mean().reindex(VERS, level=1).round(3).to_string())

P("\n== Relazioni previste / relazioni gold (somma sui casi) ==")
g = df.groupby(["tech", "version"])[["n_pred_rel", "n_rel"]].sum()
P((g.n_pred_rel / g.n_rel).unstack()[VERS].round(2).to_string())

P("\n== Confronti appaiati (stessi casi), Wilcoxon ==")
P("   prompt   = v1nc contro v0.2 (stessa lettura, stessa valutazione, solo la prima risposta)")
P("   compl.   = v1 contro v1nc  (effetto della richiesta di completamento)")
P("   lettura  = v0.2 contro v0.1 (stessi output; valutazioni diverse, quindi c'è anche il rumore del giudice)")
COMP = [("v1", "diretto"), ("v1nc", "v0.2"), ("v1", "v0.2"), ("v1", "v1nc"), ("v0.2", "v0.1"), ("v1", "v0.1")]
rows = []
for tech in ["zero-shot", "two-shot"]:
    for m in MODELS + ["TUTTI"]:
        sel = df[(df.tech == tech) & ((df.model == m) if m != "TUTTI" else True)]
        for a, b in COMP:
            A = sel[sel.version == a].set_index(["model", "sub_folder_name"]).icsoc
            B = sel[sel.version == b].set_index(["model", "sub_folder_name"]).icsoc
            j = A.index.intersection(B.index); d = A[j] - B[j]
            p = wilcoxon(d[d != 0]).pvalue if (d != 0).sum() >= 5 else float("nan")
            rows.append((tech, m, f"{a} - {b}", len(j), round(d.mean(), 3), int((d > 0).sum()), int((d < 0).sum()), p))
r = pd.DataFrame(rows, columns=["tech", "model", "confronto", "n", "diff", "vinti", "persi", "p"])
r["p"] = r.p.map(lambda x: f"{x:.4f}" if x == x else "-")
P(r.to_string(index=False))
P(f"\nBonferroni: {len(r)} confronti -> soglia {0.05 / len(r):.5f}")

P("\n== Senza i casi in crash del diretto ==")
cr = set(zip(*df[(df.version == "diretto") & df.crash][["tech", "model", "sub_folder_name"]].values.T)) if df[(df.version == "diretto") & df.crash].size else set()
ok = df[[(t_, m_, c_) not in cr for t_, m_, c_ in zip(df.tech, df.model, df.sub_folder_name)]]
for tech in ["zero-shot", "two-shot"]:
    s = ok[ok.tech == tech]
    A = s[s.version == "v1"].set_index(["model", "sub_folder_name"]).icsoc
    B = s[s.version == "diretto"].set_index(["model", "sub_folder_name"]).icsoc
    j = A.index.intersection(B.index); d = A[j] - B[j]
    P(f"  {tech}: v1 - diretto = {d.mean():+.3f} su {len(j)} casi, vinti {(d > 0).sum()} persi {(d < 0).sum()}, p = {wilcoxon(d[d != 0]).pvalue:.4f}")

P("\n== Solo i casi completati (v1 contro v1nc) ==")
c = df[df.continued & df.version.isin(["v1", "v1nc"])]
P(c.groupby(["tech", "version"])[["f1_rel", "card", "f1_inh", "icsoc"]].mean().round(3).to_string())

st = pd.read_csv(here / ".." / "run_logs" / "cavernicolo_v1_stats.csv")
st["tech"] = st.technique.map({"cav1_zero_shot": "zero-shot", "cav1_few_shot": "two-shot"})
st["model"] = st.model.str.replace(":", "-")
P("\n== Statistiche del giro v1 ==")
agg = st.groupby(["tech", "model"]).agg(casi=("case", "size"), completati=("continued", "sum"),
                                         no_relations=("reason", lambda x: (x == "no_relations").sum()),
                                         no_end=("reason", lambda x: (x == "no_end").sum()),
                                         rel0_finale=("relations_final", lambda x: (x == 0).sum()),
                                         end_prima=("has_end_first", "sum"), duplicati=("duplicates_removed", "sum"),
                                         righe_scartate=("rejected_lines", "sum"), sec_medi=("seconds", "mean"))
P(agg.reindex(MODELS, level=1).round(1).to_string())
P("\ntotale:", agg.sum(numeric_only=True).drop("sec_medi").astype(int).to_dict())
P("NB: no_relations/completati sono quelli del giro, con la lettura v0.2. Con la v0.2.1, 38 di questi 48\n"
  "    non avevano bisogno del completamento (END dopo le classi): vedi run_logs/cavernicolo_v1r_changes.csv\n"
  "    e la tabella qui sotto, che usa già la lettura corretta.")

P("\n== Prompt v0 contro v1, a parità di lettura v0.2 (dai file normalizzati) ==")
import sys
sys.path.insert(0, str(here))
import cavernicolo_v02 as V2
recs = []
for sub in sorted(p for p in root.iterdir() if p.is_dir()):
    for f in sub.glob("cavraw_*.txt"):
        name = f.name[len("cavraw_"):-4]
        pre, _, model = name.partition("_")
        model = FROM_FILE.get(model, model)
        if pre not in ("cav", "cavfew", "cav1", "cavfew1") or model not in MODELS:
            continue
        m, errors, used, norm, info = V2.parse_cav_v02(f.read_text(encoding="utf-8"))
        recs.append(dict(prompt="v1" if pre.endswith("1") else "v0", tech="two-shot" if "few" in pre else "zero-shot",
                         model=model, rel0=info["relations"] == 0, end=info["has_end"],
                         rejected=sum("not valid caveman" in e for e in errors), dup=used.get("S5_duplicates", 0)))
R = pd.DataFrame(recs)
P(R.groupby(["tech", "prompt"]).agg(output=("rel0", "size"), senza_relazioni=("rel0", "sum"), con_END=("end", "sum"),
                                     righe_scartate=("rejected", "sum"), duplicati_tolti=("dup", "sum")).to_string())
P("\nsenza relazioni nella prima risposta, per modello:")
P(R.pivot_table(index="model", columns=["tech", "prompt"], values="rel0", aggfunc="sum").reindex(MODELS).to_string())
