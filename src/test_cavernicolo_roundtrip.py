#!/usr/bin/env python3
"""Round-trip test of the caveman language (offline, no API, no LLM).

    python src/test_cavernicolo_roundtrip.py            # test only
    python src/test_cavernicolo_roundtrip.py --write    # also save dataset/<case>/cavernicolo_gold.txt
"""

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import eval as E  # noqa: E402
import cavernicolo as C  # noqa: E402


def _extract(parser, text):
    tree = E.parse_text(parser, text)
    return (E.get_from_parsed(tree, "class"), E.get_from_parsed(tree, "relationship"),
            E.get_attributes_from_parsed(tree), E.get_inheritance_from_parsed(tree))


def _score(pred, gold):
    p_cl, p_rel, p_at, p_inh = pred
    g_cl, g_rel, g_at, g_inh = gold
    r_rel = E.check_relations(p_rel, g_rel)
    return {
        "class": E.check_class(p_cl, g_cl)["f1"] if g_cl else 1.0,
        "rel": r_rel["f1"] if g_rel else 1.0,
        "card": r_rel["total_score"],
        "card_max": r_rel["len"],
        "attr": E.check_attributes(p_at, g_at)["f1"] if g_at else 1.0,
        "inh": E.check_inheritance(p_inh, g_inh)["f1"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.path.join(_HERE, "..", "dataset"))
    ap.add_argument("--write", action="store_true", help="save the caveman gold next to each plantuml.txt")
    args = ap.parse_args()

    parser = E.init_parser(os.path.join(_HERE, "..", "grammar.ebnf"))
    ok = total = 0
    words_uml = words_cav = 0
    label_cases = selfassoc_cases = 0
    for case in sorted(os.listdir(args.dataset)):
        gold_path = os.path.join(args.dataset, case, "plantuml.txt")
        if not os.path.isfile(gold_path):
            continue
        total += 1
        with open(gold_path, encoding="utf-8") as f:
            gold = f.read()

        gold_as_eval = _extract(parser, gold)
        gold_true = _extract(parser, C.strip_relation_labels(gold)[0])
        target = _score(gold_true, gold_true)

        cav = C.plantuml_to_cav(gold, parser)
        uml, errors = C.cav_to_plantuml(cav)
        real_errors = [e for e in errors if not e.startswith("warning:")]
        try:
            regenerated = _extract(parser, uml)
        except Exception as exc:
            print(f"FAIL {case}: regenerated PlantUML not parsable: {exc}")
            continue
        res = _score(regenerated, gold_true)

        perfect = (res == target and not real_errors
                   and all(res[k] == 1.0 for k in ("class", "rel", "attr", "inh")))
        ok += perfect
        notes = []
        if _score(gold_as_eval, gold_true) != target:
            label_cases += 1
            notes.append(f"labels: eval.py reads {len(gold_as_eval[1])} relations instead of {len(gold_true[1])}")
        if target["card"] < target["card_max"]:
            selfassoc_cases += 1
            notes.append(f"self-association: max reachable {target['card']}/{target['card_max']}")
        words_uml += len(gold.split())
        words_cav += len(cav.split())
        status = "ok  " if perfect else "FAIL"
        if not perfect or notes:
            print(f"{status} {case}: class={res['class']} rel={res['rel']} card={res['card']}/{res['card_max']} "
                  f"attr={res['attr']} inh={res['inh']}" + (f"   [{'; '.join(notes)}]" if notes else "")
                  + (f" errors={real_errors[:3]}" if real_errors else ""))
        if args.write:
            with open(os.path.join(args.dataset, case, "cavernicolo_gold.txt"), "w", encoding="utf-8") as f:
                f.write(cav)

    print(f"\nRound trip perfect on {ok}/{total} gold diagrams "
          f"(reference: gold read without relation labels).")
    print(f"Evaluation defects found on the gold: labels in {label_cases} cases, "
          f"self-associations in {selfassoc_cases} cases.")
    if words_uml:
        print(f"Length: gold PlantUML {words_uml} whitespace-separated tokens, caveman {words_cav} "
              f"({100 * words_cav / words_uml:.0f}%).")
    return 0 if ok == total else 1


if __name__ == "__main__":
    sys.exit(main())
