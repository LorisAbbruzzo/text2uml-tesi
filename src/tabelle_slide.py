import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

here = Path(__file__).parent
root = here / ".." / "dataset"
out_path = here / ".." / ".." / "presentazione_marco" / "tabelle_slide.tex"
if "--out" in sys.argv:
    out_path = Path(sys.argv[sys.argv.index("--out") + 1])
sys.path.insert(0, str(here))
import cavernicolo as C          # noqa: E402
import cavernicolo_v01 as V      # noqa: E402
import cavernicolo_v02 as V2     # noqa: E402

LOCAL = ["gemma4-12b", "gemma4-e4b", "phi4-14b", "qwen3.5-9b", "qwen3.5-4b"]
MODELS = LOCAL + ["gpt-4o-mini"]
FILE = {m: m.replace("-", "_", 1) if m in LOCAL else m for m in MODELS}
HIST = ["gpt-4o-mini", "microsoft-phi-4", "Qwen-Qwen3.5-4B", "google-gemma-3-4b-it"]
NAME = {"gemma4-12b": "gemma4:12b", "gemma4-e4b": "gemma4:e4b", "phi4-14b": "phi4:14b", "qwen3.5-9b": "qwen3.5:9b",
        "qwen3.5-4b": "qwen3.5:4b", "gpt-4o-mini": "gpt-4o-mini", "microsoft-phi-4": "phi-4",
        "Qwen-Qwen3.5-4B": "Qwen3.5-4B", "google-gemma-3-4b-it": "gemma-3-4b"}
VERS = ["diretto", "cav v0", "cav v0.1", "cav v1"]
TECHS = ["zero-shot", "two-shot"]
PFX = {"": ("diretto", "zero-shot"), "few": ("diretto", "two-shot"),
       "cav": ("cav v0", "zero-shot"), "cavfew": ("cav v0", "two-shot"),
       "cav01": ("cav v0.1", "zero-shot"), "cavfew01": ("cav v0.1", "two-shot"),
       "cav1": ("cav v1", "zero-shot"), "cavfew1": ("cav v1", "two-shot"),
       "cav1r": ("v1r", "zero-shot"), "cavfew1r": ("v1r", "two-shot")}


def tag(df):
    out = []
    for mn in df.model_name:
        head = mn.split("-", 1)[0]
        p, rest = (head, mn.split("-", 1)[1]) if head in PFX and head else ("", mn)
        out.append((*PFX[p], rest))
    df[["version", "tech", "model"]] = pd.DataFrame(out, index=df.index)
    return df


df = pd.concat([tag(pd.read_csv(root / f)) for f in [
    "evaluation_results_2026_definitivo_12-12.csv", "evaluation_results_cavernicolo.csv",
    "evaluation_results_cavernicolo_v1.csv", "evaluation_results_cavernicolo_v1r.csv"]], ignore_index=True)
df = df[df.version.isin(VERS + ["v1r"])].copy()
df["crash"] = df.exception_occurred.astype(str) == "True"
df["card"] = np.where(df.crash, 0.0, np.where(df.max_score > 0, df.score_rel / df.max_score, 1.0))
df["icsoc"] = df[["f1_class", "f1_rel", "f1_attr_llm", "card"]].mean(axis=1)
K = ["tech", "model", "sub_folder_name"]
r = df[df.version == "v1r"].set_index(K)
v1 = df[df.version == "cav v1"].set_index(K)
assert len(r) == 36 and r.index.isin(v1.index).all()
v1.loc[r.index, r.columns] = r
v1 = v1.reset_index(); v1["version"] = "cav v1"
df = pd.concat([df[~df.version.isin(["cav v1", "v1r"])], v1], ignore_index=True)
hist = df[(df.version == "diretto") & df.model.isin(HIST)].copy()
cav = df[df.model.isin(MODELS)].copy()
n_check = cav.groupby(["version", "tech"]).size().unstack()
assert (n_check["zero-shot"] == 270).all() and (n_check["two-shot"] == 258).all(), n_check


def sosym(g):
    w = lambda col, n: (g[col] * g[n]).sum() / g[n].sum() if g[n].sum() else np.nan
    return np.nanmean([w("f1_class", "n_classes"), w("f1_rel", "n_rel"), g.score_rel.sum() / g.max_score.sum(),
                       w("f1_attr_llm", "n_attrs"), w("f1_inh", "n_inh")])


f = lambda x, d=3: ("--" if x != x else f"{x:.{d}f}".replace(".", ","))
sg = lambda x, d=3: ("$-$" if x < 0 else "+") + f(abs(x), d)
pv = lambda p: ("$<$0,0001" if p < 1e-4 else f(p, 4))
L = []
A = L.append
A("% Generato da text2uml-main/src/tabelle_slide.py: non modificare a mano, rigenerare.")
A("% Fonti: dataset/evaluation_results_2026_definitivo_12-12.csv, evaluation_results_cavernicolo.csv,")
A("%        evaluation_results_cavernicolo_v1.csv, evaluation_results_cavernicolo_v1r.csv")


def best_mark(vals, i, fmt):
    s = fmt(vals[i])
    return r"\textbf{" + s + "}" if vals[i] == max(vals) else s


pz = pd.concat([df[(df.version == "diretto") & df.model.isin(LOCAL)], hist])
pz_order = LOCAL + HIST
A(r"\newcommand{\TabPuntoZero}{%")
A(r"\begin{tabular}{@{}lrrrrrr@{}}\toprule")
A(r"& \multicolumn{2}{c}{\textbf{ICSOC}} & \multicolumn{2}{c}{\textbf{SoSyM}} & \multicolumn{2}{c}{\textbf{Crash}}\\")
A(r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}")
A(r"\textbf{Modello} & zero & two & zero & two & zero & two\\\midrule")
ic = {t: [pz[(pz.model == m) & (pz.tech == t)].icsoc.mean() for m in pz_order] for t in TECHS}
ss = {t: [sosym(pz[(pz.model == m) & (pz.tech == t)]) for m in pz_order] for t in TECHS}
for i, m in enumerate(pz_order):
    if m == HIST[0]:
        A(r"\midrule")
    nm = NAME[m] if m in LOCAL else r"\emph{" + NAME[m] + " (storico)}"
    cr = [int(pz[(pz.model == m) & (pz.tech == t)].crash.sum()) for t in TECHS]
    A(f"{nm} & {best_mark(ic['zero-shot'], i, f)} & {best_mark(ic['two-shot'], i, f)} & "
      f"{best_mark(ss['zero-shot'], i, f)} & {best_mark(ss['two-shot'], i, f)} & {cr[0]} & {cr[1]}\\\\")
A(r"\bottomrule\end{tabular}}")

CATS = [("f1_class", "Classi F1"), ("f1_rel", "Rel. F1"), ("card", "Card."), ("f1_attr_naive", "Attr. naive"),
        ("f1_attr_syn", "Attr. syn"), ("f1_attr_llm", "Attr. LLM"), ("f1_inh", "Ered. F1"), ("icsoc", "ICSOC")]
for t, macro in [("zero-shot", "TabPuntoZeroCatZero"), ("two-shot", "TabPuntoZeroCatTwo")]:
    A(r"\newcommand{\%s}{%%" % macro)
    A(r"\begin{tabular}{@{}l" + "r" * len(CATS) + r"@{}}\toprule")
    A(r"\textbf{Modello} & " + " & ".join(r"\textbf{%s}" % c[1] for c in CATS) + r"\\\midrule")
    vals = {c: [pz[(pz.model == m) & (pz.tech == t)][c].mean() for m in pz_order] for c, _ in CATS}
    for i, m in enumerate(pz_order):
        if m == HIST[0]:
            A(r"\midrule")
        nm = NAME[m] if m in LOCAL else r"\emph{" + NAME[m] + "}"
        A(nm + " & " + " & ".join(best_mark(vals[c], i, f) for c, _ in CATS) + r"\\")
    A(r"\bottomrule\end{tabular}}")

A(r"\newcommand{\TabPuntoZeroWilcoxon}{%")
A(r"\begin{tabular}{@{}llrrr@{}}\toprule")
A(r"\textbf{Confronto} & \textbf{Tecnica} & \textbf{Diff.} & \textbf{Vinti/persi} & $p$\\\midrule")
PZC = [("phi4-14b", "microsoft-phi-4", "zero-shot", "stesso modello"), ("qwen3.5-4b", "Qwen-Qwen3.5-4B", "zero-shot", "stesso modello"),
       ("gemma4-12b", "gpt-4o-mini", "zero-shot", ""), ("gemma4-12b", "gpt-4o-mini", "two-shot", ""),
       ("gemma4-e4b", "google-gemma-3-4b-it", "zero-shot", ""), ("gemma4-e4b", "google-gemma-3-4b-it", "two-shot", ""),
       ("gemma4-e4b", "gpt-4o-mini", "two-shot", "")]
for a, b, t, note in PZC:
    X = pz[(pz.model == a) & (pz.tech == t)].set_index("sub_folder_name").icsoc
    Y = pz[(pz.model == b) & (pz.tech == t)].set_index("sub_folder_name").icsoc
    j = X.index.intersection(Y.index); d = X[j] - Y[j]
    lab = f"{NAME[a]} vs {NAME[b]}" + (f" ({note})" if note else "")
    A(f"{lab} & {t} & {sg(d.mean())} & {(d > 0).sum()}/{(d < 0).sum()} & {pv(wilcoxon(d[d != 0]).pvalue)}\\\\")
A(r"\bottomrule\end{tabular}}")

for agg, fn, macro in [("ICSOC", lambda g: g.icsoc.mean(), "TabCavICSOC"), ("SoSyM", sosym, "TabCavSoSyM")]:
    A(r"\newcommand{\%s}{%%" % macro)
    A(r"\begin{tabular}{@{}lrrrr|rrrr@{}}\toprule")
    A(r"& \multicolumn{4}{c|}{\textbf{Zero-shot}} & \multicolumn{4}{c}{\textbf{Two-shot}}\\")
    A(r"\textbf{Modello} & " + " & ".join(VERS * 2) + r"\\\midrule")
    for m in MODELS + ["MEDIA"]:
        if m == "MEDIA":
            A(r"\midrule")
        cells = []
        for t in TECHS:
            sel = cav[cav.tech == t] if m == "MEDIA" else cav[(cav.tech == t) & (cav.model == m)]
            if m == "MEDIA" and agg == "SoSyM":
                vals = [np.mean([fn(sel[(sel.version == v) & (sel.model == mm)]) for mm in MODELS]) for v in VERS]
            else:
                vals = [fn(sel[sel.version == v]) for v in VERS]
            cells += [best_mark(vals, i, f) for i in range(4)]
        A((r"\textbf{Media dei 6}" if m == "MEDIA" else NAME[m]) + " & " + " & ".join(cells) + r"\\")
    if agg == "ICSOC":
        cr = [str(int(cav[(cav.tech == t) & (cav.version == v)].crash.sum())) for t in TECHS for v in VERS]
        A(r"Crash & " + " & ".join(cr) + r"\\")
    A(r"\bottomrule\end{tabular}}")

PRF = [("Classi", "class"), ("Relazioni", "rel"), ("Attributi (LLM)", "attr_llm"), ("Ereditarietà", "inh")]
for t, macro in [("zero-shot", "TabCavCatZero"), ("two-shot", "TabCavCatTwo")]:
    A(r"\newcommand{\%s}{%%" % macro)
    A(r"\begin{tabular}{@{}llrrrr@{}}\toprule")
    A(r"\textbf{Categoria} & & " + " & ".join(r"\textbf{%s}" % v for v in VERS) + r"\\\midrule")
    s = cav[cav.tech == t]
    for lab, k in PRF:
        for j, (mk, ml) in enumerate([("precision", "P"), ("recall", "R"), ("f1", "F1")]):
            vals = [s[s.version == v][f"{mk}_{k}"].mean() for v in VERS]
            A((lab if j == 0 else "") + f" & {ml} & " + " & ".join(best_mark(vals, i, f) for i in range(4)) + r"\\")
        A(r"\addlinespace[2pt]")
    for lab, c in [("Cardinalità", "card"), ("Attributi naive", "f1_attr_naive"), ("Attributi sinonimi", "f1_attr_syn")]:
        vals = [s[s.version == v][c].mean() for v in VERS]
        A(f"{lab} & {'score' if c == 'card' else 'F1'} & " + " & ".join(best_mark(vals, i, f) for i in range(4)) + r"\\")
    g = s.groupby("version")[["n_pred_rel", "n_rel"]].sum()
    A(r"Relazioni previste / gold & & " + " & ".join(f(g.loc[v, "n_pred_rel"] / g.loc[v, "n_rel"], 2) for v in VERS) + r"\\")
    A(r"\midrule \textbf{ICSOC} & & " + " & ".join(best_mark([s[s.version == v].icsoc.mean() for v in VERS], i, f) for i in range(4)) + r"\\")
    A(r"\bottomrule\end{tabular}}")

for t, macro in [("zero-shot", "TabModCatZero"), ("two-shot", "TabModCatTwo")]:
    A(r"\newcommand{\%s}{%%" % macro)
    A(r"\begin{tabular}{@{}l" + "rr" * 5 + r"@{}}\toprule")
    cats = [("f1_class", "Classi F1"), ("f1_rel", "Rel. F1"), ("card", "Card."), ("f1_attr_llm", "Attr. LLM"), ("f1_inh", "Ered. F1")]
    A("& " + " & ".join(r"\multicolumn{2}{c}{\textbf{%s}}" % c[1] for c in cats) + r"\\")
    A("".join(r"\cmidrule(lr){%d-%d}" % (2 + 2 * i, 3 + 2 * i) for i in range(5)))
    A(r"\textbf{Modello} & " + " & ".join(["dir.", "v1"] * 5) + r"\\\midrule")
    for m in MODELS:
        s = cav[(cav.tech == t) & (cav.model == m)]
        cells = []
        for c, _ in cats:
            a, b = s[s.version == "diretto"][c].mean(), s[s.version == "cav v1"][c].mean()
            cells += [f(a, 2), (r"\meglio{%s}" % f(b, 2)) if b - a >= 0.02 else (r"\peggio{%s}" % f(b, 2)) if a - b >= 0.02 else f(b, 2)]
        A(NAME[m] + " & " + " & ".join(cells) + r"\\")
    A(r"\bottomrule\end{tabular}}")

COMP = [("cav v1", "diretto"), ("cav v1", "cav v0.1"), ("cav v0.1", "diretto"), ("cav v0", "diretto"), ("cav v1", "cav v0")]
rows = []
for a, b in COMP:
    for t in TECHS:
        s = cav[cav.tech == t]
        X = s[s.version == a].set_index(["model", "sub_folder_name"]).icsoc
        Y = s[s.version == b].set_index(["model", "sub_folder_name"]).icsoc
        j = X.index.intersection(Y.index); d = X[j] - Y[j]
        rows.append((a, b, t, d.mean(), (d > 0).sum(), (d < 0).sum(), wilcoxon(d[d != 0]).pvalue))
per_model = []
for m in MODELS:
    for t in TECHS:
        s = cav[(cav.tech == t) & (cav.model == m)]
        X = s[s.version == "cav v1"].set_index("sub_folder_name").icsoc
        Y = s[s.version == "diretto"].set_index("sub_folder_name").icsoc
        j = X.index.intersection(Y.index); d = X[j] - Y[j]
        per_model.append((m, t, d.mean(), (d > 0).sum(), (d < 0).sum(), wilcoxon(d[d != 0]).pvalue))
n_tests = len(rows) + len(per_model)
bonf = 0.05 / n_tests
sig = lambda p: r"\textbf{%s}" % pv(p) if p < bonf else pv(p)
A(r"\newcommand{\BonfN}{%d}\newcommand{\BonfSoglia}{%s}" % (n_tests, f(bonf, 4)))
A(r"\newcommand{\TabWilcoxon}{%")
A(r"\begin{tabular}{@{}lrrr|rrr@{}}\toprule")
A(r"& \multicolumn{3}{c|}{\textbf{Zero-shot} (270 casi)} & \multicolumn{3}{c}{\textbf{Two-shot} (258 casi)}\\")
A(r"\textbf{Confronto, tutti i modelli} & diff. & v/p & $p$ & diff. & v/p & $p$\\\midrule")
for i in range(0, len(rows), 2):
    z, w = rows[i], rows[i + 1]
    A(f"{z[0]} vs {z[1]} & {sg(z[3])} & {z[4]}/{z[5]} & {sig(z[6])} & {sg(w[3])} & {w[4]}/{w[5]} & {sig(w[6])}\\\\")
A(r"\midrule \multicolumn{7}{@{}l}{\textit{cav v1 vs diretto, per modello}}\\")
for i in range(0, len(per_model), 2):
    z, w = per_model[i], per_model[i + 1]
    A(f"{NAME[z[0]]} & {sg(z[2])} & {z[3]}/{z[4]} & {sig(z[5])} & {sg(w[2])} & {w[3]}/{w[4]} & {sig(w[5])}\\\\")
A(r"\bottomrule\end{tabular}}")
crashkeys = set(map(tuple, cav[(cav.version == "diretto") & cav.crash][K].values))
ok = cav[[tuple(x) not in crashkeys for x in cav[K].values]]
for t, macro in [("zero-shot", "SenzaCrashZero"), ("two-shot", "SenzaCrashTwo")]:
    s = ok[ok.tech == t]
    X = s[s.version == "cav v1"].set_index(["model", "sub_folder_name"]).icsoc
    Y = s[s.version == "diretto"].set_index(["model", "sub_folder_name"]).icsoc
    j = X.index.intersection(Y.index); d = X[j] - Y[j]
    A(r"\newcommand{\%s}{%s (p = %s, %d casi)}" % (macro, sg(d.mean()), pv(wilcoxon(d[d != 0]).pvalue), len(j)))
cr_cases = cav[(cav.version == "diretto") & cav.crash]
rec = cav[cav.version == "cav v1"].set_index(K).loc[[tuple(x) for x in cr_cases[K].values]].icsoc
A(r"\newcommand{\CrashRecupero}{%s}" % f(rec.mean()))

n_assoc = lambda model: sum(isinstance(x, C.Assoc) for x in model.relations)
rej = {v: {t: {} for t in TECHS} for v in ["cav v0", "cav v0.1", "cav v1"]}
lines = {t: {} for t in TECHS}; lines1 = {t: {} for t in TECHS}
noassoc = {v: 0 for v in ["cav v0", "cav v0.1", "cav v1 (prima risposta)", "cav v1"]}
dup = {"prompt v0": 0, "prompt v1": 0}
for sub in sorted(p for p in root.iterdir() if p.is_dir()):
    for m in MODELS:
        for t, p0, p1 in [("zero-shot", "cav", "cav1"), ("two-shot", "cavfew", "cavfew1")]:
            f0 = sub / f"cavraw_{p0}_{FILE[m]}.txt"
            if f0.exists():
                txt = f0.read_text(encoding="utf-8")
                n = sum(1 for l in txt.splitlines() if l.strip() and not l.strip().startswith("```"))
                lines[t][m] = lines[t].get(m, 0) + n
                m0, e0 = C.parse_cav(txt); m1, e1, _, _ = V.parse_cav_v01(txt)
                _, _, u2, _, _ = V2.parse_cav_v02(txt)
                rej["cav v0"][t][m] = rej["cav v0"][t].get(m, 0) + sum("not valid caveman" in e for e in e0)
                rej["cav v0.1"][t][m] = rej["cav v0.1"][t].get(m, 0) + sum("not valid caveman" in e for e in e1)
                noassoc["cav v0"] += n_assoc(m0) == 0
                noassoc["cav v0.1"] += n_assoc(m1) == 0
                dup["prompt v0"] += u2.get("S5_duplicates", 0)
            f1 = sub / f"cavraw_{p1}_{FILE[m]}.txt"
            if f1.exists():
                txt = f1.read_text(encoding="utf-8")
                n = sum(1 for l in txt.splitlines() if l.strip() and not l.strip().startswith("```"))
                lines1[t][m] = lines1[t].get(m, 0) + n
                mm, ee, uu, _, info = V2.parse_cav_v02(txt)
                rej["cav v1"][t][m] = rej["cav v1"][t].get(m, 0) + sum("not valid caveman" in e for e in ee)
                noassoc["cav v1 (prima risposta)"] += info["relations"] == 0
                dup["prompt v1"] += uu.get("S5_duplicates", 0)
                cont = sub / f"cavcont_{p1}_{FILE[m]}.txt"
                if (info["relations"] == 0 or (not info["has_end"] and uu.get("S5_duplicates", 0) == 0)) and cont.exists():
                    head = "\n".join(l for l in txt.splitlines() if V2._plain(l).rstrip(":").strip() != "END")
                    mm = V2.parse_cav_v02(head.rstrip() + "\n" + cont.read_text(encoding="utf-8"))[0]
                noassoc["cav v1"] += n_assoc(mm) == 0
A(r"\newcommand{\TabFormatoModelli}{%")
A(r"\begin{tabular}{@{}lrrr|rrr@{}}\toprule")
A(r"& \multicolumn{3}{c|}{\textbf{Zero-shot}} & \multicolumn{3}{c}{\textbf{Two-shot}}\\")
A(r"\textbf{Modello} & cav v0 & cav v0.1 & cav v1 & cav v0 & cav v0.1 & cav v1\\\midrule")
tot = {k: [0, 0] for k in ["cav v0", "cav v0.1", "cav v1"]}
for m in MODELS:
    cells = []
    for t in TECHS:
        for v in ["cav v0", "cav v0.1", "cav v1"]:
            den = lines1[t][m] if v == "cav v1" else lines[t][m]
            cells.append(f(100 * rej[v][t][m] / den, 1) + r"\%")
    A(NAME[m] + " & " + " & ".join(cells) + r"\\")
A(r"\midrule \textbf{Righe scartate} & " + " & ".join(str(sum(rej[v][t].values())) for t in TECHS for v in ["cav v0", "cav v0.1", "cav v1"]) + r"\\")
A(r"\bottomrule\end{tabular}}")
A(r"\newcommand{\RigheTotVzero}{%d}\newcommand{\RigheTotVzerouno}{%d}\newcommand{\RigheTotVuno}{%d}" %
  tuple(sum(sum(rej[v][t].values()) for t in TECHS) for v in ["cav v0", "cav v0.1", "cav v1"]))
A(r"\newcommand{\NoAssocVzero}{%d}\newcommand{\NoAssocVzerouno}{%d}\newcommand{\NoAssocVunoPrima}{%d}\newcommand{\NoAssocVuno}{%d}" %
  tuple(noassoc[k] for k in ["cav v0", "cav v0.1", "cav v1 (prima risposta)", "cav v1"]))
A(r"\newcommand{\DupVzero}{%d}\newcommand{\DupVuno}{%d}" % (dup["prompt v0"], dup["prompt v1"]))

for t, macro in [("zero-shot", "GrafZero"), ("two-shot", "GrafTwo")]:
    for v, key in zip(VERS, ["Dir", "Vzero", "Vzerouno", "Vuno"]):
        coords = " ".join(f"({i + 1},{cav[(cav.tech == t) & (cav.model == m) & (cav.version == v)].icsoc.mean():.4f})"
                          for i, m in enumerate(MODELS))
        A(r"\newcommand{\%s%s}[1]{\addplot[#1] coordinates {%s};}" % (macro, key, coords))
for t, macro in [("zero-shot", "GrafCatZero"), ("two-shot", "GrafCatTwo")]:
    for v, key in zip(VERS, ["Dir", "Vzero", "Vzerouno", "Vuno"]):
        s = cav[(cav.tech == t) & (cav.version == v)]
        coords = " ".join(f"({i + 1},{s[c].mean():.4f})" for i, c in enumerate(["f1_class", "f1_rel", "card", "f1_attr_llm", "f1_inh"]))
        A(r"\newcommand{\%s%s}[1]{\addplot[#1] coordinates {%s};}" % (macro, key, coords))

out_path.write_text("\n".join(L) + "\n", encoding="utf-8")
print(f"scritto {out_path.resolve()} ({len(L)} righe), Bonferroni su {n_tests} confronti: {bonf:.5f}")
print("righe scartate:", {v: sum(sum(rej[v][t].values()) for t in TECHS) for v in rej}, "| senza associazioni:", noassoc, "| duplicati:", dup)
