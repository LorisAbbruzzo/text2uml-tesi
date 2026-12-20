#!/usr/bin/env python3
"""ricompila_cavernicolo.py - recompile the saved raw caveman (cavraw_*) offline.

    python src/ricompila_cavernicolo.py --version v0
    python src/ricompila_cavernicolo.py --version v01
    python src/ricompila_cavernicolo.py --version v1r
"""

import argparse
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cavernicolo as C        # noqa: E402
import cavernicolo_v01 as V    # noqa: E402
import cavernicolo_v02 as V2   # noqa: E402

RULES = ["R1_markdown", "R2_empty_class", "R3_block_attrs", "R4_isa_attrs", "R5_uml_inherit",
         "R6_uml_arrow", "R7_paren_label", "R8_no_dash", "R9_enum_word", "R10_attr_fix", "R10_attr_dropped"]
NEW_PREFIX = {"cav_": "cav01_", "cavfew_": "cavfew01_"}


def _rejected(errors):
    return sum("not valid caveman" in e for e in errors)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=["v0", "v01", "v02", "v1r"], required=True)
    ap.add_argument("--dataset", default=str(Path(__file__).parent / ".." / "dataset"))
    args = ap.parse_args()
    root = Path(args.dataset).resolve()
    if args.version == "v1r":
        return _v1r(root)
    raws = sorted(r for r in root.glob("*/cavraw_*.txt") if r.name.startswith(("cavraw_cav_", "cavraw_cavfew_")))
    if not raws:
        sys.exit("No cavraw_* files found: run run_cavernicolo.py first.")

    if args.version == "v0":
        same = diff = missing = 0
        for raw in raws:
            name = raw.name[len("cavraw_"):]
            res = raw.parent / f"result_{name}"
            text = raw.read_text(encoding="utf-8")
            expected = C.model_to_plantuml(C.parse_cav(text)[0]) if text.strip() else ""
            if not res.exists():
                missing += 1
            elif res.read_text(encoding="utf-8") == expected:
                same += 1
            else:
                diff += 1
                print("DIFFERENT:", res.relative_to(root))
        print(f"v0 check: {same} identical, {diff} different, {missing} missing (of {len(raws)})")
        return

    if args.version == "v02":
        n = 0
        for raw in raws:
            name = raw.name[len("cavraw_"):]
            pfx = next(p for p in NEW_PREFIX if name.startswith(p))
            text = raw.read_text(encoding="utf-8")
            m2, e2, used, norm, info = V2.parse_cav_v02(text)
            new = {"cav_": "cav02_", "cavfew_": "cavfew02_"}[pfx]
            (raw.parent / f"result_{new}{name[len(pfx):]}").write_text(C.model_to_plantuml(m2) if text.strip() else "",
                                                                       encoding="utf-8")
            (raw.parent / f"cavnorm02_{name}").write_text(norm, encoding="utf-8")
            n += 1
        print(f"v0.2: {n} files written (result_cav02_*, result_cavfew02_*, cavnorm02_*)")
        return

    stats_path = (Path(__file__).parent / ".." / "run_logs" / "cavernicolo_v01_stats.csv").resolve()
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    with open(stats_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case", "file", "rejected_v0", "rejected_v01", "classes_v0", "classes_v01",
                    "relations_v0", "relations_v01"] + RULES)
        n = 0
        for raw in raws:
            name = raw.name[len("cavraw_"):]
            pfx = next((p for p in NEW_PREFIX if name.startswith(p)), None)
            if pfx is None:
                continue
            model_part = name[len(pfx):]
            text = raw.read_text(encoding="utf-8")
            m0, e0 = C.parse_cav(text)
            m1, e1, used, norm = V.parse_cav_v01(text)
            out = raw.parent / f"result_{NEW_PREFIX[pfx]}{model_part}"
            out.write_text(C.model_to_plantuml(m1) if text.strip() else "", encoding="utf-8")
            (raw.parent / f"cavnorm01_{name}").write_text(norm, encoding="utf-8")
            w.writerow([raw.parent.name, name, _rejected(e0), _rejected(e1), len(m0.classes), len(m1.classes),
                        len(m0.relations), len(m1.relations)] + [used.get(r, 0) for r in RULES])
            n += 1
    print(f"v0.1: {n} files written (result_cav01_*, result_cavfew01_*, cavnorm01_*). Stats: {stats_path}")


def _v1r(root: Path):
    out_csv = (Path(__file__).parent / ".." / "run_logs" / "cavernicolo_v1r_changes.csv").resolve()
    raws = sorted(r for r in root.glob("*/cavraw_*.txt") if r.name.startswith(("cavraw_cav1_", "cavraw_cavfew1_")))
    changed = same = 0
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case", "file", "used_continuation_before", "uses_continuation_now", "reason_now",
                    "relations_first_now", "relations_final_now", "section_end_lines"])
        for raw in raws:
            name = raw.name[len("cavraw_"):]
            pfx = name.split("_", 1)[0]
            first = raw.read_text(encoding="utf-8")
            old = raw.parent / f"result_{name}"
            cont_f = raw.parent / f"cavcont_{name}"
            m1, e1, used1, norm1, info1 = V2.parse_cav_v02(first)
            reason = ""
            if info1["relations"] == 0:
                reason = "no_relations"
            elif not info1["has_end"] and used1.get("S5_duplicates", 0) == 0:
                reason = "no_end"
            if reason and cont_f.exists():
                head = "\n".join(l for l in first.splitlines() if V2._plain(l).rstrip(":").strip() != "END")
                m, e, used, norm, info = V2.parse_cav_v02(head.rstrip() + "\n" + cont_f.read_text(encoding="utf-8"))
            else:
                m, e, used, norm, info = m1, e1, used1, norm1, info1
            new_text = C.model_to_plantuml(m) if first.strip() else ""
            if old.exists() and old.read_text(encoding="utf-8") == new_text:
                same += 1
                continue
            new_name = name.replace(pfx + "_", pfx + "r_", 1)
            (raw.parent / f"result_{new_name}").write_text(new_text, encoding="utf-8")
            (raw.parent / f"cavnorm1r_{name}").write_text(norm, encoding="utf-8")
            w.writerow([raw.parent.name, name, cont_f.exists(), bool(reason and cont_f.exists()), reason,
                        info1["relations"], info["relations"], used1.get("S2_section_end", 0)])
            changed += 1
    print(f"v1r: {changed} files changed (written as result_cav1r_* / result_cavfew1r_*), {same} identical. "
          f"List: {out_csv}")


if __name__ == "__main__":
    main()
