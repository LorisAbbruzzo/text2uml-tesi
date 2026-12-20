#!/usr/bin/env python3
"""cavernicolo.py - "Caveman" intermediate language v0 for Text2UML.

    python src/cavernicolo.py to-plantuml file.cav
    python src/cavernicolo.py to-cav dataset/GasStation_TUW/plantuml.txt
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field

from lark import Lark, Token, Tree
from lark.exceptions import LarkError

_HERE = os.path.dirname(os.path.abspath(__file__))
_GRAMMAR = os.path.join(_HERE, "..", "cavernicolo.lark")
_LINE_PARSER: Lark | None = None


def _line_parser() -> Lark:
    global _LINE_PARSER
    if _LINE_PARSER is None:
        with open(_GRAMMAR, encoding="utf-8") as f:
            _LINE_PARSER = Lark(f.read(), start="line", parser="lalr")
    return _LINE_PARSER


@dataclass
class Klass:
    name: str
    attrs: list[tuple[str, str | None]] = field(default_factory=list)
    abstract: bool = False


@dataclass
class Enum:
    name: str
    values: list[str] = field(default_factory=list)


@dataclass
class Assoc:
    a: str
    card_a: str | None
    b: str
    card_b: str | None
    label: str | None = None


@dataclass
class Isa:
    child: str
    parent: str


@dataclass
class Model:
    classes: dict[str, Klass] = field(default_factory=dict)
    enums: dict[str, Enum] = field(default_factory=dict)
    relations: list[Assoc | Isa] = field(default_factory=list)


def _clean_lines(text: str):
    """Yield (line_number, line) skipping blanks, comments and markdown fences."""
    for i, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("//") or line.startswith("```"):
            continue
        yield i, line


def _type_str(node: Tree) -> str:
    parts = [t for t in node.children if isinstance(t, Token)]
    names = [t.value for t in parts if t.type == "NAME"]
    s = names[0]
    if len(names) > 1:
        s += "<" + ",".join(names[1:]) + ">"
    if any(t.type == "ARRAY" for t in parts):
        s += "[]"
    return s


def parse_cav(text: str) -> tuple[Model, list[str]]:
    model = Model()
    errors: list[str] = []
    parser = _line_parser()
    for lineno, line in _clean_lines(text):
        try:
            tree = parser.parse(line)
        except LarkError as exc:
            errors.append(f"line {lineno}: not valid caveman, skipped: {line!r} ({type(exc).__name__})")
            continue
        kind = tree.data
        tok = [c for c in tree.children if isinstance(c, Token)]
        if kind == "class_line":
            abstract = any(t.type == "ABSTRACT" for t in tok)
            name = next(t.value for t in tok if t.type == "NAME")
            k = model.classes.get(name)
            if k is None:
                k = model.classes[name] = Klass(name)
            elif k.attrs:
                errors.append(f"line {lineno}: class {name} declared twice, attributes merged")
            k.abstract = k.abstract or abstract
            for a in (c for c in tree.children if isinstance(c, Tree) and c.data == "attr"):
                aname = a.children[0].value
                atype = _type_str(a.children[1]) if len(a.children) > 1 else None
                if (aname, atype) not in k.attrs:
                    k.attrs.append((aname, atype))
        elif kind == "enum_line":
            names = [t.value for t in tok if t.type == "NAME"]
            e = model.enums.setdefault(names[0], Enum(names[0]))
            e.values.extend(v for v in names[1:] if v not in e.values)
        elif kind == "rel_line":
            names = [t for t in tok if t.type == "NAME"]
            cards = [t for t in tok if t.type == "CARD"]
            label = next((t.value.strip() for t in tok if t.type == "LABEL"), None)
            dash = _dash_pos(line)
            card_a = next((c.value for c in cards if c.start_pos < dash), None)
            card_b = next((c.value for c in cards if c.start_pos > dash), None)
            model.relations.append(Assoc(names[0].value, card_a, names[1].value, card_b, label))
        elif kind == "isa_line":
            names = [t.value for t in tok if t.type == "NAME"]
            model.relations.append(Isa(child=names[0], parent=names[1]))
    known = set(model.classes) | set(model.enums)
    for r in model.relations:
        ends = (r.a, r.b) if isinstance(r, Assoc) else (r.child, r.parent)
        for e in ends:
            if e not in known:
                errors.append(f"warning: {e} is used in a relation but never declared")
                known.add(e)
    return model, errors


def _dash_pos(line: str) -> int:
    m = re.search(r"--", line)
    return m.start() if m else len(line)


def _safe_label(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9_ ]+", " ", label).strip()


def model_to_plantuml(model: Model) -> str:
    out = ["@startuml", ""]
    for k in model.classes.values():
        head = ("abstract class " if k.abstract else "class ") + k.name
        if k.attrs:
            out.append(head + " {")
            for name, typ in k.attrs:
                out.append(f"  {name} : {typ}" if typ else f"  {name}")
            out.append("}")
        else:
            out.append(head)
    for e in model.enums.values():
        if e.values:
            out.append(f"enum {e.name} {{")
            out.extend(f"  {v}" for v in e.values)
            out.append("}")
        else:
            out.append(f"enum {e.name}")
    out.append("")
    for r in model.relations:
        if isinstance(r, Isa):
            out.append(f"{r.parent} <|-- {r.child}")
        else:
            ca = f' "{r.card_a}"' if r.card_a else ""
            cb = f'"{r.card_b}" ' if r.card_b else ""
            out.append(f"{r.a}{ca} -- {cb}{r.b}")
    out += ["", "@enduml", ""]
    return "\n".join(out)


def cav_to_plantuml(text: str) -> tuple[str, list[str]]:
    model, errors = parse_cav(text)
    return model_to_plantuml(model), errors


def _node(n) -> str:
    return n.data.value if hasattr(n.data, "value") else n.data


def strip_relation_labels(plantuml: str) -> tuple[str, dict[int, str]]:
    """Same function as in eval.py (single copy there): removes ': label' from"""
    sys.path.insert(0, _HERE)
    import eval as E  # noqa: E402
    return E.strip_relation_labels(plantuml)


def plantuml_to_model(plantuml: str, parser: Lark | None = None) -> tuple[Model, list[str]]:
    sys.path.insert(0, _HERE)
    import eval as E  # noqa: E402  (heavy import, only needed here)

    if parser is None:
        parser = E.init_parser(os.path.join(_HERE, "..", "grammar.ebnf"))
    plantuml, labels_by_line = strip_relation_labels(plantuml)
    tree = E.parse_text(parser, plantuml)
    model = Model()
    notes: list[str] = []

    abstract_names = set(re.findall(r"abstract\s+class\s+([A-Za-z_][A-Za-z0-9_]*)", plantuml))
    for name in E.get_from_parsed(tree, "class"):
        model.classes.setdefault(name, Klass(name, abstract=name in abstract_names))
    for cls, attr in E.get_attributes_from_parsed(tree):
        name, _, typ = attr.partition(":")
        entry = (name, typ or None)
        k = model.classes.setdefault(cls, Klass(cls))
        if entry not in k.attrs:
            k.attrs.append(entry)

    for en in tree.find_pred(lambda v: _node(v) == "enum"):
        ename = next(c for c in en.children if isinstance(c, Tree) and _node(c) == "enum_name").children[0].value
        e = model.enums.setdefault(ename, Enum(ename))
        for enumerator in en.find_pred(lambda v: _node(v) == "enumerator"):
            e.values.append(enumerator.children[0].value)
        model.classes.pop(ename, None)

    for rel_node in tree.find_pred(lambda v: _node(v) == "relationship"):
        if _node(rel_node.children[0]) == "relationship_state":
            continue
        one = rel_node.children[0].children
        if not one or not isinstance(one[0], Tree) or _node(one[0]) != "arrow_end_1":
            notes.append("n-ary relation '(A, B) .. C' not supported in v0, skipped")
            continue
        end1 = one[0].children[0].value
        end2 = card1 = card2 = label = None
        seen_body = False
        inh_head = None
        for ch in one:
            if not isinstance(ch, Tree):
                continue
            kind = _node(ch)
            if kind == "arrow_body":
                seen_body = True
            elif kind == "cardinality":
                v = ch.children[0].value.strip('"').strip()
                if seen_body:
                    card2 = v
                else:
                    card1 = v
            elif kind in ("arrow_head_1", "arrow_head_2"):
                for t in ch.children:
                    if hasattr(t, "value") and t.value.strip() in ("<|", "|>"):
                        inh_head = kind
            elif kind == "arrow_end_2":
                end2 = ch.children[0].value
        raw_label = labels_by_line.get(one[0].children[0].line)
        label = raw_label.strip('"<> ') if raw_label else None
        if inh_head == "arrow_head_1":
            model.relations.append(Isa(child=end2, parent=end1))
        elif inh_head == "arrow_head_2":
            model.relations.append(Isa(child=end1, parent=end2))
        else:
            model.relations.append(Assoc(end1, card1, end2, card2, label))

    for pair in E.get_inheritance_from_parsed(tree):
        parent, child = pair
        if not any(isinstance(r, Isa) and r.parent == parent and r.child == child for r in model.relations):
            model.relations.append(Isa(child=child, parent=parent))
    return model, notes


def model_to_cav(model: Model) -> str:
    out = []
    for k in model.classes.values():
        head = ("abstract " if k.abstract else "") + k.name
        if k.attrs:
            head += ": " + ", ".join(f"{n} {t}" if t else n for n, t in k.attrs)
        out.append(head)
    for e in model.enums.values():
        out.append(f"enum {e.name}" + (": " + ", ".join(e.values) if e.values else ""))
    out.append("")
    for r in model.relations:
        if isinstance(r, Isa):
            out.append(f"{r.child} ISA {r.parent}")
        else:
            parts = [r.a] + ([r.card_a] if r.card_a else []) + ["--"] + ([r.card_b] if r.card_b else []) + [r.b]
            line = " ".join(parts)
            if r.label and _safe_label(r.label):
                line += f" : {_safe_label(r.label)}"
            out.append(line)
    return "\n".join(out).strip() + "\n"


def plantuml_to_cav(plantuml: str, parser: Lark | None = None) -> str:
    model, _ = plantuml_to_model(plantuml, parser)
    return model_to_cav(model)


def _main(argv: list[str]) -> int:
    if len(argv) != 3 or argv[1] not in ("to-plantuml", "to-cav"):
        print(__doc__)
        return 2
    with open(argv[2], encoding="utf-8") as f:
        text = f.read()
    if argv[1] == "to-plantuml":
        uml, errors = cav_to_plantuml(text)
        for e in errors:
            print("[cav] " + e, file=sys.stderr)
        print(uml)
    else:
        print(plantuml_to_cav(text))
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv))
