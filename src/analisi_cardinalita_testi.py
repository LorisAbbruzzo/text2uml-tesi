"""Prima ricognizione per il dizionario delle cardinalità (offline)."""
import re
import sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1])
cases = sorted(p for p in root.iterdir() if p.is_dir() and (p / "description.md").exists())

PATTERNS = {
    "each / every": r"\b(each|every)\b",
    "at least one": r"\bat least (one|1)\b",
    "at least N": r"\bat least (two|three|four|five|\d+)\b",
    "at most / up to / maximum": r"\b(at most|up to|maximum|max\.?|no more than)\b",
    "exactly": r"\bexactly\b",
    "one or more": r"\b(one|1) or more\b",
    "zero or more / any number": r"\b(zero or more|any number of|arbitrary|arbitrarily many)\b",
    "several / multiple / many": r"\b(several|multiple|many)\b",
    "a number of / a list of / a set of": r"\ba (number|list|set|collection) of\b",
    "only one / a single / one and only": r"\b(only one|a single|one and only one|single)\b",
    "optional / may / can": r"\b(optional(ly)?|may|can)\b",
    "must / always": r"\b(must|always)\b",
    "no / none / not necessarily": r"\b(none|not necessarily|does not have to|need not)\b",
    "numeri in cifre": r"\b\d+\b",
}

text_hits, case_hits = Counter(), Counter()
for c in cases:
    t = (c / "description.md").read_text(encoding="utf-8", errors="replace").lower()
    for k, pat in PATTERNS.items():
        n = len(re.findall(pat, t))
        text_hits[k] += n
        case_hits[k] += n > 0

print(f"{len(cases)} casi\n")
print(f"{'espressione':40} {'occorrenze':>10} {'casi':>6}")
for k in PATTERNS:
    print(f"{k:40} {text_hits[k]:>10} {case_hits[k]:>6}")

card = Counter()
REL = re.compile(r'"([^"]+)"\s*[-.<>|*o]+\s*"([^"]+)"')
for c in cases:
    for line in (c / "plantuml.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        for a, b in REL.findall(line):
            card[a.strip()] += 1
            card[b.strip()] += 1
print("\ncardinalità nei gold (estremi di relazione):")
tot = sum(card.values())
for k, v in card.most_common(15):
    print(f"  {k:10} {v:5}  {v / tot:6.1%}")
print(f"  totale     {tot}")
