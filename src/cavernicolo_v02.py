#!/usr/bin/env python3
"""cavernicolo_v02.py - reading of the caveman language, v0.2 (13/12)."""

from __future__ import annotations

import collections
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cavernicolo as C        # noqa: E402
import cavernicolo_v01 as V    # noqa: E402

_SECTIONS = {"classes", "class", "relations", "relation", "relationships", "associations",
             "inheritance", "inheritances", "enums", "enumerations"}
_HEADINGS = _SECTIONS | {"generalization", "generalizations", "specialization", "specializations",
                         "attributes", "notation", "output", "diagram", "classdiagram"}


def _plain(line: str) -> str:
    s = re.sub(r"^(?:[-*+•#]+\s*|\d+[.)]\s+)", "", line.strip())
    return s.replace("**", "").replace("`", "").strip()


def _is_end(p: str) -> bool:
    w = p.rstrip(":").strip()
    return w.upper() == "END" and w == w.upper()


def _is_section(p: str) -> bool:
    word = p.rstrip(":").strip().lower().replace(" ", "")
    return word in _SECTIONS and (p.isupper() or p.endswith(":") or word in {"classes", "relations"})


def pre_normalize(text: str) -> tuple[str, collections.Counter, dict]:
    used = collections.Counter()
    info = {"has_relations_section": False, "has_end": False}
    lines = []
    raws = text.splitlines()
    for k, raw in enumerate(raws):
        p = _plain(raw)
        word = p.rstrip(":").strip().lower().replace(" ", "")
        if _is_end(p):
            if any(_is_section(_plain(r)) for r in raws[k + 1:]):
                used["S2_section_end"] += 1
                continue
            info["has_end"] = True
            used["S2_end"] += 1
            break
        if _is_section(p):
            if word.startswith("relation"):
                info["has_relations_section"] = True
            used["S1_sections"] += 1
            continue
        if p.endswith(":") and word in _HEADINGS:
            used["S3_headings"] += 1
            continue
        lines.append(raw)
    out, i = [], 0
    while i < len(lines):
        out.append(lines[i])
        if re.fullmatch(rf"{V.NAME}\s*:", _plain(lines[i])):
            j = i + 1
            while j < len(lines) and re.fullmatch(r"[A-Z][A-Z0-9_]+", _plain(lines[j]) or "-"):
                j += 1
            if j - (i + 1) >= 2:
                used["S4_enum_values"] += j - (i + 1)
                i = j
                continue
        i += 1
    return "\n".join(out), used, info


MAX_COPIES = 2


def dedupe(model: C.Model) -> int:
    """S5: keep at most MAX_COPIES of the same relation (same ends, cardinalities and label, in"""
    seen, keep, dropped = collections.Counter(), [], 0
    for r in model.relations:
        if isinstance(r, C.Assoc):
            k = (r.a, r.card_a or "", r.b, r.card_b or "", r.label or "")
            k2 = (r.b, r.card_b or "", r.a, r.card_a or "", r.label or "")
            key, limit = min(k, k2), MAX_COPIES
        else:
            key, limit = ("ISA", r.child, r.parent), 1
        if seen[key] >= limit:
            dropped += 1
            continue
        seen[key] += 1
        keep.append(r)
    model.relations = keep
    return dropped


def parse_cav_v02(text: str):
    """(Model, errors, rule counts, normalised text, info)."""
    pre, used, info = pre_normalize(text)
    norm, used1 = V.normalize(pre)
    used.update(used1)
    model, errors = C.parse_cav(norm)
    used["S5_duplicates"] += dedupe(model)
    info["relations"] = sum(isinstance(r, C.Assoc) for r in model.relations)
    info["isa"] = sum(isinstance(r, C.Isa) for r in model.relations)
    return model, errors, +used, norm, info


if __name__ == "__main__":
    m, e, u, n, info = parse_cav_v02(open(sys.argv[1], encoding="utf-8").read())
    print(C.model_to_plantuml(m))
    print("\n# rules:", dict(u), "| info:", info, file=sys.stderr)
