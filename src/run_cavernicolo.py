#!/usr/bin/env python3
"""run_cavernicolo.py - generation with the "caveman" intermediate language.

    python src/run_cavernicolo.py --config src/config_cavernicolo.yaml
    python src/run_cavernicolo.py --config src/config_cavernicolo.yaml --cases GasStation_TUW BankAccount
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run as R            # noqa: E402  helpers only, run.py is not modified
import cavernicolo as C    # noqa: E402

log = R.log


_CAV_BASE = """\
You will be asked by the user to create a UML class diagram from specification text, written in the
compact notation described below. Do so in the most clear way possible and assign molteplicity.

The notation has one fact per line:

- a class with its attributes, written as "Name Type" and separated by commas:
  Book: Title String, Author String, PublicationDate Date
- a class without attributes is just its name:
  Shelf
- an abstract class:
  abstract Employee: Name String
- an enumeration:
  enum Genre: Novel, Essay
- a relation between two classes, with the multiplicity of each end (use * for many):
  Book 1..1 -- 1..* Page
- inheritance, written as child ISA parent:
  Novel ISA Book

Names are single words without spaces (for example FuelPump).
Do include attributes for classes. Use no description on the relations.
Adapt the cardinality to each case. Where no specific cardinality is specified, use the default 0..*.
If necessary, feel free to use inheritance.
The notation has to describe the class diagram. In generating the diagram perform this steps in order

1. Extract class from text
2. Extract attributes for each class
3. Extract relations form text and look for the inheritance
4. Assign the relation to the corresponding class
5. Add cardinality to the relations

Put everything in this order: first all classes and then all relations. In our example would be:

Book: Title String, Author String, PublicationDate Date
Page: Content String

Book 1..1 -- 1..* Page

Output only the notation, without futher text or explaination."""

_INSURANCE_CAV = """\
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
Customer 0..* -- 0..1 Broker"""

_GASSTATION_CAV = """\
CardHolder: Name String, Suspended Boolean
Invoice: Number Int, Discount Double, status String
InvoiceLine: Number Int
GasStation: Name String
Pump: Type String, InUse Boolean, RefillThreshold Double, Blocked Boolean
RefuelTurn: RefuelTurnNumber Int
CashTurn

Pump 1 -- 0..* RefuelTurn
Pump 1 -- 0..* CashTurn
GasStation 1 -- 0..* Pump
CardHolder 1 -- 0..* Invoice
CardHolder 1 -- 0..* RefuelTurn
Invoice 1 -- 0..* InvoiceLine
RefuelTurn 1 -- 0..1 InvoiceLine"""

_PROMPT_CAV_ZERO = ChatPromptTemplate([
    ("system", _CAV_BASE),
    ("user", "Transform into the notation this specification text: {text}"),
])

_PROMPT_CAV_FEW = PromptTemplate.from_template(
    _CAV_BASE.replace("{", "{{").replace("}", "}}") + """

##############

Here is an example of how should be done.

The specificartion example text is:

""" + R._INSURANCE_SPEC.replace("{", "{{").replace("}", "}}") + """

The corresponding notation is:

""" + _INSURANCE_CAV + """

################

Here is another example:

Specification text:

""" + R._GASSTATION_SPEC.replace("{", "{{").replace("}", "}}") + """

The notation is:

""" + _GASSTATION_CAV + """

##############

The specification text is:

{text}

##############

Based on the example, the notation output is:
""")

_TECHNIQUES = {
    "cav_zero_shot": (_PROMPT_CAV_ZERO, "cav_"),
    "cav_few_shot":  (_PROMPT_CAV_FEW, "cavfew_"),
}


_STATS_HEADER = ["timestamp", "case", "technique", "provider", "model", "seconds",
                 "caveman_lines", "rejected_lines", "warnings", "classes", "relations", "empty_output"]


def _count_lines(raw: str) -> int:
    return sum(1 for _ in C._clean_lines(raw))


def process_dataset_cav(root: Path, chain, prefix: str, technique: str, prov: str, model: str,
                        timeout: int, stats_path: Path, force: bool = False,
                        skip_folders: set | None = None, only_folders: set | None = None):
    safe_model = R._safe_model_name(model)
    subfolders = sorted(p for p in root.iterdir() if p.is_dir())
    if only_folders:
        missing = only_folders - {p.name for p in subfolders}
        if missing:
            log.warning("Cases not found in the dataset (check the name): %s", ", ".join(sorted(missing)))
        subfolders = [p for p in subfolders if p.name in only_folders]
    new_file = not stats_path.exists()
    with open(stats_path, "a", newline="", encoding="utf-8") as fstats:
        writer = csv.writer(fstats)
        if new_file:
            writer.writerow(_STATS_HEADER)
        t_all = time.time()
        for sub in tqdm(subfolders, desc=f"{prefix}{safe_model}", leave=False):
            if skip_folders and sub.name in skip_folders:
                log.info("    skip example case: %s", sub.name)
                continue
            desc = sub / "description.md"
            if not desc.is_file():
                continue
            out_file = sub / f"result_{prefix}{safe_model}.txt"
            raw_file = sub / f"cavraw_{prefix}{safe_model}.txt"
            if out_file.exists() and out_file.stat().st_size > 0 and not force:
                log.info("    skip existing output: %s", out_file.relative_to(root))
                continue
            text = desc.read_text(encoding="utf-8")
            cb = R._UsageCallback()
            t0 = time.time()
            raw = R._run_chain(chain, text, timeout, cb)
            secs = time.time() - t0
            raw_file.write_text(raw, encoding="utf-8")
            if not raw.strip():
                out_file.write_text("", encoding="utf-8")
                writer.writerow([datetime.now().isoformat(timespec="seconds"), sub.name, technique, prov,
                                 model, f"{secs:.1f}", 0, 0, 0, 0, 0, True])
                continue
            model_obj, errors = C.parse_cav(raw)
            uml = C.model_to_plantuml(model_obj)
            out_file.write_text(uml, encoding="utf-8")
            rejected = [e for e in errors if "not valid caveman" in e]
            warnings = [e for e in errors if e not in rejected]
            if rejected:
                log.info("    %s: %d line(s) rejected by the caveman grammar, e.g. %s",
                         sub.name, len(rejected), rejected[0][:120])
            writer.writerow([datetime.now().isoformat(timespec="seconds"), sub.name, technique, prov, model,
                             f"{secs:.1f}", _count_lines(raw), len(rejected), len(warnings),
                             len(model_obj.classes), len(model_obj.relations), False])
            fstats.flush()
    return time.time() - t_all


def main():
    ap = argparse.ArgumentParser(description="Text2UML generation with the caveman language")
    ap.add_argument("--config", required=True, help="YAML config (e.g. src/config_cavernicolo.yaml)")
    ap.add_argument("--force", action="store_true", help="Recompute and overwrite existing result files")
    ap.add_argument("--cases", nargs="+", default=None, help="Process only these cases")
    args = ap.parse_args()

    script_dir = Path(__file__).parent
    R._setup_logging(script_dir / "run_cavernicolo.log")
    with open(args.config, encoding="utf-8") as f:
        import yaml
        cfg = yaml.safe_load(f)
    root = (script_dir / cfg["dataset_path"]).resolve()
    timeout = cfg.get("timeout", 600)
    stats_path = (script_dir / ".." / "run_logs" / "cavernicolo_stats.csv").resolve()
    stats_path.parent.mkdir(parents=True, exist_ok=True)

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
    if not jobs:
        log.warning("No enabled technique/provider/model combinations found.")
        return
    log.info("Caveman run: %d job(s) on %s", len(jobs), root)
    for tech, prov, model, pcfg, skip in tqdm(jobs, desc="jobs"):
        log.info("  %s  |  %s  |  %s", tech, prov, model)
        llm = None
        try:
            llm = R._make_llm(prov, model, pcfg)
            prompt, prefix = _TECHNIQUES[tech]
            chain = prompt | llm | StrOutputParser()
            secs = process_dataset_cav(root, chain, prefix, tech, prov, model, timeout, stats_path,
                                       force=args.force, skip_folders=skip or None,
                                       only_folders=set(args.cases) if args.cases else None)
            log.info("    time=%.1fs", secs)
        except Exception as exc:
            log.error("    FAILED - %s: %s", type(exc).__name__, exc)
        finally:
            R._free_vram(llm)
    log.info("Statistics per case: %s", stats_path)
    log.info("Done.")


if __name__ == "__main__":
    main()
