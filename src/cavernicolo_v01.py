#!/usr/bin/env python3
"""cavernicolo_v01.py - tolerant reading of the caveman language (v0.1)."""

from __future__ import annotations

import collections
import os
import re
import sys

from lark.exceptions import LarkError

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cavernicolo as C  # noqa: E402

NAME = r"[A-Za-z_][A-Za-z0-9_]*"
CARD = r"[0-9*]+(?:\.\.[0-9*]+)?"
_STOP = {"the", "a", "an", "of", "from", "to", "and", "or", "with", "for", "in", "on", "is", "are",
         "has", "have", "can", "include", "includes", "which", "that", "contains", "each", "by", "as"}
_NOT_CLASSES = {"note", "notes", "example", "output", "notation", "relations", "relationships",
                "classes", "attributes", "explanation", "association", "associations", "inheritance",
                "summary", "here", "this", "enumerations", "enums"}
_COLLECTIONS = {"List", "Set", "Collection", "Array", "Map"}
_ASSOC_ARROW = r"(?:-->|<--|\.\.>|<\.\.|\*--|--\*|o--|--o|<-|->|-{3,}|--)"


def _valid(line: str) -> bool:
    try:
        C._line_parser().parse(line)
        return True
    except LarkError:
        return False


def _split_top(s: str) -> list[str]:
    """Split on commas that are not inside <>, () or {}."""
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "<({":
            depth += 1
        elif ch in ">)}":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    return [x.strip() for x in out if x.strip()]


def _is_prose(tokens: list[str], text: str) -> bool:
    return (len(tokens) > 4 or text.rstrip().endswith(".")
            or any(t.lower() in _STOP for t in tokens))


def _camel(words: list[str]) -> str:
    return words[0] + "".join(w[:1].upper() + w[1:] for w in words[1:])


def _fix_attr(elem: str):
    """Return ('ok', 'Name Type'), ('drop', None) or ('prose', None)."""
    e = elem.strip()
    e = re.sub(r"\b(List|Set|Collection|Array)\s*\(\s*(" + NAME + r")\s*\)", r"\1<\2>", e)
    e = re.sub(r"\bEnum\s*\(\s*(" + NAME + r")\s*\)", r"\1", e)
    e = re.sub(r"\s*\bEnum\s*\{[^}]*\}", "", e)
    tokens = e.split()
    if not tokens or "--" in e:
        return "drop", None
    if _is_prose(tokens, e):
        return "prose", None
    typ_re = rf"{NAME}(?:<{NAME}(?:,{NAME})*>)?(?:\[\])?"
    if not all(re.fullmatch(NAME, t) for t in tokens[:-1]) or not re.fullmatch(typ_re, tokens[-1]):
        return "drop", None
    if len(tokens) == 1:
        return "ok", tokens[0]
    if len(tokens) >= 3 and tokens[-2] in _COLLECTIONS:
        return "ok", f"{_camel(tokens[:-2])} {tokens[-2]}<{tokens[-1]}>"
    return "ok", f"{_camel(tokens[:-1])} {tokens[-1]}"


def _class_line(head: str, rest: str):
    """Rewrite 'Class: attrs' with tolerant attributes. Returns (line, n_dropped) or None (prose)."""
    m = re.fullmatch(rf"(abstract\s+)?({NAME})", head.strip())
    if not m or m.group(2).lower() in _NOT_CLASSES:
        return None
    attrs, dropped = [], 0
    for elem in _split_top(rest):
        kind, val = _fix_attr(elem)
        if kind == "prose":
            return None
        if kind == "drop":
            dropped += 1
        else:
            attrs.append(val)
    line = head.strip() + (": " + ", ".join(attrs) if attrs else "")
    return (line, dropped) if _valid(line) else None


def normalize(text: str) -> tuple[str, collections.Counter]:
    """Rewrite almost-valid caveman into v0 caveman. Returns (text, rule counts)."""
    used = collections.Counter()
    out: list[str] = []
    block: list | None = None

    def flush():
        nonlocal block
        if block is not None:
            head, attrs = block
            out.append(head + (": " + ", ".join(attrs) if attrs else ""))
            block = None

    for raw in text.splitlines():
        s = raw.strip()
        if not s or s.startswith(("#", "//", "```")):
            flush()
            out.append(raw)
            continue
        t = re.sub(r"^(?:[-*+•]\s+|\d+[.)]\s+)", "", s)
        t = t.replace("**", "").replace("`", "").strip()
        md = t != s
        if md:
            used["R1_markdown"] += 1
        s = t
        if _valid(s):
            flush()
            out.append(s)
            continue
        if block is not None and ":" not in s and "--" not in s:
            kind, val = _fix_attr(s)
            if kind == "ok" and " " in val:
                block[1].append(val)
                used["R3_block_attrs"] += 1
                continue
        flush()
        m = re.fullmatch(rf"((?:abstract\s+)?({NAME}))\s*:", s)
        if m and m.group(2).lower() not in _NOT_CLASSES:
            block = [m.group(1), []]
            used["R2_empty_class"] += 1
            continue
        m = re.fullmatch(rf"({NAME})\s+ISA\s+({NAME})\s*:\s*(.*)", s)
        if m:
            isa = f"{m.group(1)} ISA {m.group(2)}"
            if not m.group(3):
                out.append(isa)
                block = [m.group(1), []]
                used["R4_isa_attrs"] += 1
                continue
            cl = _class_line(m.group(1), m.group(3))
            if cl:
                out.extend([isa, cl[0]])
                used["R4_isa_attrs"] += 1
                used["R10_attr_dropped"] += cl[1]
                continue
        m = re.fullmatch(rf"({NAME})\s*<\|(?:-+|\.+)\s*({NAME})", s)
        if m:
            out.append(f"{m.group(2)} ISA {m.group(1)}")
            used["R5_uml_inherit"] += 1
            continue
        m = re.fullmatch(rf"({NAME})\s*(?:-+|\.+)\|>\s*({NAME})", s)
        if m:
            out.append(f"{m.group(1)} ISA {m.group(2)}")
            used["R5_uml_inherit"] += 1
            continue
        r = re.sub(r'"\s*(' + CARD + r')\s*"', r"\1", s)
        r7 = re.sub(r"\s*\([^()]*\)\s*$", "", r)
        m = re.fullmatch(rf"({NAME})\s*({CARD})?\s*{_ASSOC_ARROW}\s*({CARD})?\s*({NAME})(\s*:\s*.+)?", r7)
        if m:
            cand = f"{m.group(1)} {m.group(2) or ''} -- {m.group(3) or ''} {m.group(4)}{m.group(5) or ''}"
            cand = re.sub(r"\s+", " ", cand).strip()
            if _valid(cand):
                out.append(cand)
                if r7 != r:
                    used["R7_paren_label"] += 1
                if r != s or not re.search(rf"\s--\s|{CARD}--|--{CARD}", r7):
                    used["R6_uml_arrow"] += 1
                continue
        m = re.fullmatch(rf"({NAME})\s+({CARD})\s+(?:({CARD})\s+)?({NAME})", r7)
        if m:
            cand = (f"{m.group(1)} {m.group(2)} -- {m.group(3)} {m.group(4)}" if m.group(3)
                    else f"{m.group(1)} -- {m.group(2)} {m.group(4)}")
            if _valid(cand):
                out.append(cand)
                used["R8_no_dash"] += 1
                if r7 != r:
                    used["R7_paren_label"] += 1
                continue
        m = re.fullmatch(rf"({NAME})\s+[Ee]num\s*:\s*(.+)", s)
        if m:
            cand = f"enum {m.group(1)}: {m.group(2)}"
            if _valid(cand):
                out.append(cand)
                used["R9_enum_word"] += 1
                continue
        m = re.fullmatch(rf"((?:abstract\s+)?{NAME})\s*:\s*(.+)", s)
        if m:
            cl = _class_line(m.group(1), m.group(2))
            if cl:
                out.append(cl[0])
                used["R10_attr_fix"] += 1
                used["R10_attr_dropped"] += cl[1]
                continue
        if md:
            used["R1_markdown"] -= 1
        out.append(s)
    flush()
    return "\n".join(out), used


def parse_cav_v01(text: str):
    """(Model, errors, rule counts): normalize, then the unchanged v0 compiler."""
    norm, used = normalize(text)
    model, errors = C.parse_cav(norm)
    return model, errors, used, norm


if __name__ == "__main__":
    src = open(sys.argv[1], encoding="utf-8").read()
    norm, used = normalize(src)
    print(norm)
    print("\n# rules:", dict(used), file=sys.stderr)
