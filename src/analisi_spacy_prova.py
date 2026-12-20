"""Prova offline: cosa vede spaCy (NER, POS, dipendenze) in un testo del dataset."""
import sys
from collections import Counter

import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp(open(sys.argv[1], encoding="utf-8").read())

print("== NER (entità con nome) ==")
print(Counter((e.text, e.label_) for e in doc.ents).most_common(20))

print("\n== noun chunks (lemma della testa), più frequenti ==")
print(Counter(nc.root.lemma_.lower() for nc in doc.noun_chunks if nc.root.pos_ in ("NOUN", "PROPN")).most_common(20))

print("\n== soggetto - verbo - oggetto ==")
for tok in doc:
    if tok.pos_ in ("VERB", "AUX") and tok.dep_ in ("ROOT", "conj", "relcl", "advcl"):
        subj = [c for c in tok.children if c.dep_ in ("nsubj", "nsubjpass")]
        obj = [c for c in tok.children if c.dep_ in ("dobj", "attr", "pobj")]
        prep = [p for p in tok.children if p.dep_ == "prep"]
        obj += [c for p in prep for c in p.children if c.dep_ == "pobj"]
        if subj and obj:
            def np_(t):
                mods = [c.text for c in t.children if c.dep_ in ("compound", "amod", "nummod", "det", "quantmod")]
                return " ".join(mods + [t.text])
            print(f"  {np_(subj[0])!r:30} {tok.lemma_:10} {', '.join(np_(o) for o in obj)}")

print("\n== POS di una frase ==")
s = list(doc.sents)[1]
print(" ".join(f"{t.text}/{t.pos_}/{t.dep_}" for t in s))
