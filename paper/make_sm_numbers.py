#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_sm_numbers.py -- the numbers of the sections, theorems and tables of the Supplemental Material (supplement.aux) for main.tex: tables/sm_numbers.tex."""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
aux = open(os.path.join(HERE, "supplement.aux"), encoding="utf-8").read()
rows = [(k, n) for k, n in re.findall(r"\\newlabel\{([^{}]+)\}\{\{([^{}]*)\}", aux) if n and k.split(":")[0] in ("thm", "cor", "prop", "lem", "ssec", "stab", "eq")]
open(os.path.join(HERE, "tables", "sm_numbers.tex"), "w", encoding="utf-8", newline="\n").write("".join("\\smdef{%s}{%s}\n" % r for r in rows))
print("%d numbers of the Supplemental Material" % len(rows))
