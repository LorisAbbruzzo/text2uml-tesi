#!/usr/bin/env python3
"""run_cavernicolo_v1.py - generation with the caveman language, prompt v1 (13/12).

    python src/run_cavernicolo_v1.py --config src/config_cavernicolo_v1.yaml
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.runnables import RunnableLambda
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run as R                 # noqa: E402  helpers only
import cavernicolo as C         # noqa: E402
import cavernicolo_v02 as V2    # noqa: E402

log = R.log


_CAV1_BASE = """\
You will be asked by the user to create a UML class diagram from specification text, written in the
compact notation described below. Do so in the most clear way possible and assign molteplicity.

The answer always has these three parts, in this order:

CLASSES
one line for each class or enumeration
RELATIONS
one line for each relation and for each inheritance
END

Lines in CLASSES:
- a class with its attributes, written as "Name Type" and separated by commas:
  Book: Title String, Author String, PublicationDate Date, Tags List<String>
- a class without attributes is just its name, without colon:
  Shelf
- an abstract class:
  abstract Employee: Name String
- an enumeration, with all its values on the same line:
  enum Genre: Novel, Essay

Lines in RELATIONS:
- a relation between two classes, with "--" between them and the multiplicity of each end (use * for many):
  Book 1..1 -- 1..* Page
- inheritance, written as child ISA parent:
  Novel ISA Book

All names, also the attribute names, are single words without spaces (for example FuelPump, PhoneNumber).
Do include attributes for classes. Use no description on the relations.
Adapt the cardinality to each case. Where no specific cardinality is specified, use the default 0..*.
If necessary, feel free to use inheritance.
Work in this order: extract the classes from the text, then the attributes of each class, then the relations
and the inheritance, assign each relation to the corresponding classes, and finally add the cardinality.

The RELATIONS part is mandatory: the classes of a diagram are connected, so write every relation, each one
only once, and then write END.

In our example the answer would be:

CLASSES
Book: Title String, Author String, PublicationDate Date
Page: Content String
RELATIONS
Book 1..1 -- 1..* Page
END

Output only the notation: no titles, no lists, no explanation, and nothing after END."""

_INSURANCE_CAV1 = """\
CLASSES
Customer: Name String, email String
InsurancePolicy: Type String, MonthlyPrice Double, YearlyPrice Double
Contract: Status String, InvoiceFrequency String
Invoice
Broker: Name String
Claim: CompensationTotal Double
ClaimCase: Status String, CompensationDecision String
Report
Estimator: AreaOfExpertise String
CompensationPayment: PaymentDate Date
RELATIONS
Customer 1 -- 0..* Contract
Contract 1 -- 0..* Invoice
InsurancePolicy 1 -- 0..* Contract
Contract 1 -- 0..* ClaimCase
Customer 1 -- 0..* Claim
Claim 1 -- 0..* ClaimCase
ClaimCase 1 -- 0..* CompensationPayment
Estimator 0..* -- 0..* ClaimCase
ClaimCase -- Report
Estimator -- Report
Customer 0..* -- 0..1 Broker
END"""

_GASSTATION_CAV1 = """\
CLASSES
CardHolder: Name String, Suspended Boolean
Invoice: Number Int, Discount Double, status String
InvoiceLine: Number Int
GasStation: Name String
Pump: Type String, InUse Boolean, RefillThreshold Double, Blocked Boolean
RefuelTurn: RefuelTurnNumber Int
CashTurn
RELATIONS
Pump 1 -- 0..* RefuelTurn
Pump 1 -- 0..* CashTurn
GasStation 1 -- 0..* Pump
CardHolder 1 -- 0..* Invoice
CardHolder 1 -- 0..* RefuelTurn
Invoice 1 -- 0..* InvoiceLine
RefuelTurn 1 -- 0..1 InvoiceLine
END"""


def _esc(s: str) -> str:
    return s.replace("{", "{{").replace("}", "}}")


_PROMPT_CAV1_ZERO = ChatPromptTemplate([
    ("system", _esc(_CAV1_BASE)),
    ("user", "Transform into the notation this specification text: {text}"),
])

_PROMPT_CAV1_FEW = PromptTemplate.from_template(
    _esc(_CAV1_BASE) + """

##############

Here is an example of how should be done.

The specificartion example text is:

""" + _esc(R._INSURANCE_SPEC) + """

The corresponding notation is:

""" + _INSURANCE_CAV1 + """

################

Here is another example:

Specification text:

""" + _esc(R._GASSTATION_SPEC) + """

The notation is:

""" + _GASSTATION_CAV1 + """

##############

The specification text is:

{text}

##############

Based on the example, the notation output is:
""")

_CONTINUE = ("Your answer stopped before it was complete. Continue it now: write the RELATIONS part with every "
             "relation between the classes you listed, each one only once, and then END. "
             "Do not repeat the classes and do not add explanations.")

_TECHNIQUES = {
    "cav1_zero_shot": (_PROMPT_CAV1_ZERO, "cav1_"),
    "cav1_few_shot": (_PROMPT_CAV1_FEW, "cavfew1_"),
}

_STATS = ["timestamp", "case", "technique", "provider", "model", "seconds", "seconds_continue",
          "continued", "reason", "relations_first", "isa_first", "relations_final", "isa_final",
          "classes_final", "rejected_lines", "has_end_first", "has_end_final", "duplicates_removed",
          "empty_output"]


def _messages_for(prompt, text: str):
    """The first-turn messages, so that the continuation can be appended to them."""
    pv = prompt.invoke({"text": text})
    return list(pv.to_messages())


def _compile(text: str):
    m, errors, used, norm, info = V2.parse_cav_v02(text)
    rejected = sum("not valid caveman" in e for e in errors)
    return m, rejected, used, norm, info


def process_dataset_v1(root: Path, llm, prompt, prefix: str, technique: str, prov: str, model: str,
                       timeout: int, stats_path: Path, allow_continue: bool, force=False,
                       skip_folders=None, only_folders=None):
    safe = R._safe_model_name(model)
    nc_prefix = prefix.rstrip("_") + "nc_"
    chain = prompt | llm | StrOutputParser()
    subs = sorted(p for p in root.iterdir() if p.is_dir())
    if only_folders:
        missing = only_folders - {p.name for p in subs}
        if missing:
            log.warning("Cases not found in the dataset (check the name): %s", ", ".join(sorted(missing)))
        subs = [p for p in subs if p.name in only_folders]
    new = not stats_path.exists() or stats_path.stat().st_size == 0
    with open(stats_path, "a", newline="", encoding="utf-8") as fs:
        w = csv.writer(fs)
        if new:
            w.writerow(_STATS)
        t_all = time.time()
        for sub in tqdm(subs, desc=f"{prefix}{safe}", leave=False):
            if skip_folders and sub.name in skip_folders:
                continue
            desc = sub / "description.md"
            if not desc.is_file():
                continue
            out = sub / f"result_{prefix}{safe}.txt"
            if out.exists() and out.stat().st_size > 0 and not force:
                log.info("    skip existing output: %s", out.relative_to(root))
                continue
            for old in (sub / f"result_{nc_prefix}{safe}.txt", sub / f"cavcont_{prefix}{safe}.txt"):
                old.unlink(missing_ok=True)
            text = desc.read_text(encoding="utf-8")
            cb = R._UsageCallback()
            t0 = time.time()
            first = R._run_chain(chain, text, timeout, cb)
            secs = time.time() - t0
            (sub / f"cavraw_{prefix}{safe}.txt").write_text(first, encoding="utf-8")
            if not first.strip():
                out.write_text("", encoding="utf-8")
                w.writerow([datetime.now().isoformat(timespec="seconds"), sub.name, technique, prov, model,
                            f"{secs:.1f}", 0, False, "empty", 0, 0, 0, 0, 0, 0, False, False, 0, True])
                continue
            m1, rej1, used1, norm1, info1 = _compile(first)
            reason = ""
            if info1["relations"] == 0:
                reason = "no_relations"
            elif not info1["has_end"] and used1.get("S5_duplicates", 0) == 0:
                reason = "no_end"
            final, secs2, cont = first, 0.0, ""
            if reason and allow_continue:
                msgs = _messages_for(prompt, text) + [AIMessage(content=first), HumanMessage(content=_CONTINUE)]
                cont_chain = RunnableLambda(lambda _x, _m=msgs: _m) | llm | StrOutputParser()
                t1 = time.time()
                cont = R._run_chain(cont_chain, "", timeout, cb)
                secs2 = time.time() - t1
                (sub / f"cavcont_{prefix}{safe}.txt").write_text(cont, encoding="utf-8")
                (sub / f"result_{nc_prefix}{safe}.txt").write_text(C.model_to_plantuml(m1), encoding="utf-8")
                head = "\n".join(l for l in first.splitlines() if V2._plain(l).rstrip(":").strip() != "END")
                final = head.rstrip() + "\n" + cont
                log.info("    %s: %s -> asked the model to finish (%.1fs)", sub.name, reason, secs2)
            m, rej, used, norm, info = _compile(final) if final is not first else (m1, rej1, used1, norm1, info1)
            out.write_text(C.model_to_plantuml(m), encoding="utf-8")
            (sub / f"cavnorm1_{prefix}{safe}.txt").write_text(norm, encoding="utf-8")
            w.writerow([datetime.now().isoformat(timespec="seconds"), sub.name, technique, prov, model,
                        f"{secs:.1f}", f"{secs2:.1f}", bool(reason and allow_continue), reason,
                        info1["relations"], info1["isa"], info["relations"], info["isa"], len(m.classes), rej,
                        info1["has_end"], info["has_end"] or ("END" in cont), used.get("S5_duplicates", 0), False])
            fs.flush()
    return time.time() - t_all


def main():
    ap = argparse.ArgumentParser(description="Text2UML generation with the caveman language, prompt v1")
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--cases", nargs="+", default=None)
    args = ap.parse_args()
    here = Path(__file__).parent
    R._setup_logging(here / "run_cavernicolo_v1.log")
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = (here / cfg["dataset_path"]).resolve()
    timeout = cfg.get("timeout", 600)
    allow_continue = cfg.get("continue_if_incomplete", True)
    stats = (here / ".." / "run_logs" / "cavernicolo_v1_stats.csv").resolve()
    stats.parent.mkdir(parents=True, exist_ok=True)
    jobs = []
    for tech, tcfg in cfg.get("techniques", {}).items():
        if not tcfg.get("enabled", False):
            continue
        if tech not in _TECHNIQUES:
            log.warning("Unknown technique %r - skipping (known: %s)", tech, ", ".join(_TECHNIQUES))
            continue
        for prov, pcfg in cfg.get("providers", {}).items():
            if pcfg.get("enabled", False):
                for model in pcfg.get("models", []):
                    jobs.append((tech, prov, model, pcfg, set(tcfg.get("skip_folders", []))))
    log.info("Caveman v1 run: %d job(s) on %s (finishing request: %s)", len(jobs), root, allow_continue)
    for tech, prov, model, pcfg, skip in tqdm(jobs, desc="jobs"):
        log.info("  %s  |  %s  |  %s", tech, prov, model)
        llm = None
        try:
            llm = R._make_llm(prov, model, pcfg)
            prompt, prefix = _TECHNIQUES[tech]
            secs = process_dataset_v1(root, llm, prompt, prefix, tech, prov, model, timeout, stats,
                                      allow_continue, force=args.force, skip_folders=skip or None,
                                      only_folders=set(args.cases) if args.cases else None)
            log.info("    time=%.1fs", secs)
        except Exception as exc:
            log.error("    FAILED - %s: %s", type(exc).__name__, exc)
        finally:
            R._free_vram(llm)
    log.info("Statistics per case: %s", stats)
    log.info("Done.")


if __name__ == "__main__":
    main()
