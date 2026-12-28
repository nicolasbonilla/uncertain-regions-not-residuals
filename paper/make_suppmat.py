#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_suppmat.py -- the entry of the Supplemental Material in the reference list of main.tex (refs_supp.bib), with every reference that only the supplement cites."""
import io
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
FOR = ("proofs of all theorems, the tables of the decisions of the two released networks and the predictions made from them, networks of other groups, "
       "all rules that were tried on the processor and in simulations, the limits that were missed, and other uses of a network")


def rd(f):
    return io.open(os.path.join(HERE, *f.split("/")), encoding="utf-8").read()


def cites(f):
    """keys in the order of the text, with the inputs of the text"""
    s = re.sub(r"\\input\{((?:tables|figures)/\w+)\}", lambda m: rd(m.group(1) + ".tex"), rd(f))
    keys = [k.strip() for m in re.finditer(r"\\(?:online)?cite[a-zA-Z]*(?:\[[^\]]*\])*\{([^}]*)\}", re.sub(r"(?<!\\)%.*", "", s)) for k in m.group(1).split(",")]
    return list(dict.fromkeys(keys))


main, supplement = cites("main.tex"), cites("supplement.tex")
only = [k for k in supplement if k not in main]
io.open(os.path.join(HERE, "refs_supp.bib"), "w", encoding="utf-8", newline="\n").write(
    "@misc{suppmat, note = {See Supplemental Material at [URL will be inserted by publisher], which includes Refs.~\\cite{%s}, for %s}}\n" % (",".join(only), FOR))
print("%d references in the text, %d in the supplement, %d only there" % (len(main), len(supplement), len(only)))
