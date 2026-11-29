"""Tokenizer shared by keyword search and the tests."""
from __future__ import annotations

import re

STOPWORDS = set("""a an and are as at be but by can do does for from has have how i if in is it its me my of on or
so that the their them there these they this to was what when which who will with you your any some should would
could about into than then also just more most very too""".split())

_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def _stem(t: str) -> str:
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
        return t[:-1]
    return t


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]
