"""Answer checking: every sentence must be backed by the sources it cites.

Steps
1. Split the draft answer into claims (sentences and bullet points).
2. Drop citations to IDs that were never retrieved (made-up citations).
3. For each claim, ask a small local NLI model (natural language inference: "does text A support
   statement B?") whether any cited source entails it. A claim with no citation is checked against
   all sources and, if supported, gets the citation added ("citation repair").
4. Numbers (prices, ratings) must literally appear in a cited source.
5. Unsupported claims are removed. If nothing supported is left, the answer becomes "I don't know".
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

CITE = re.compile(r"\[<?([A-Za-z0-9\-, <>]+)>?\]")
ID = re.compile(r"^(P\d+(?:-R\d+)?|I\d+)$")
NUM = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s?(?:/5|%|stars?|reviews?)")
FILLER_SENT = re.compile(r"^(here (are|is)|based on|some options|i found|these|overall|in summary|to sum up|"
                         r"you might|consider|options include)\b", re.I)


@dataclass
class Claim:
    text: str
    cited: list[str]
    supported: bool = False
    score: float = 0.0
    reason: str = ""
    repaired: bool = False


@dataclass
class Verdict:
    answer: str
    claims: list[Claim] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)

    @property
    def n_claims(self) -> int:
        return len(self.claims)

    @property
    def n_supported(self) -> int:
        return sum(c.supported for c in self.claims)

    @property
    def groundedness(self) -> float:
        return self.n_supported / self.n_claims if self.claims else 0.0

    @property
    def citations(self) -> list[str]:
        out = []
        for c in self.claims:
            if c.supported:
                out += [x for x in c.cited if x not in out]
        return out


def split_lines(text: str) -> list[list[str]]:
    """Lines (bullets/paragraphs), each split into sentences. Citations stay with the sentence before them."""
    out = []
    for line in text.splitlines():
        line = re.sub(r"^(?:[-*•]+|\d+[.)])\s*", "", line.strip())
        line = re.sub(r"^\*+|(?<=\s)\*+(?=\w)|(?<=\w)\*+", "", line)  # leftover markdown emphasis
        if not line:
            continue
        sents = [x.strip() for x in re.split(r"(?<=[.!?\]])\s+(?=[A-Z\[])", line) if x.strip()]
        merged: list[str] = []
        for x in sents:  # a sentence that is only citations belongs to the previous sentence
            if merged and (re.fullmatch(r"(\[[^\]]+\][\s.,]*)+", x) or _ABBREV_END.search(merged[-1])):
                merged[-1] += " " + x
            else:
                merged.append(x)
        out.append(merged)
    return out


_ABBREV_END = re.compile(r"(?:\b[A-Za-z]\.){2,}$|\b(?:Dr|Mr|Mrs|Ms|vs|etc|St|No)\.$")


def split_claims(text: str) -> list[str]:
    return [s for line in split_lines(text) for s in line]


def parse_citations(sentence: str) -> list[str]:
    ids = []
    for group in CITE.findall(sentence.replace("<", "").replace(">", "")):
        for x in re.split(r"[,\s]+", group):
            x = x.strip()
            if ID.match(x) and x not in ids:
                ids.append(x)
    return ids


_CITE_PHRASE = re.compile(r"\s*,?\s*\(?\b(?:as (?:seen|noted|mentioned|stated|shown) in|according to|see|per|in|from|by)\s+"
                          r"(?:\[[^\]]+\](?:\s*(?:,|and)\s*)?)+\)?", re.I)
_LEAD_CITES = re.compile(r"^(?:\[[^\]]+\](?:\s*(?:,|and)\s*)?)+\s*(?=(?:also\s+)?[a-z])")


def strip_citations(sentence: str) -> str:
    s = sentence.replace("**", "")
    s = _CITE_PHRASE.sub("", s)                      # "as seen in [A] and [B]" -> ""
    # "[P1-R2] and [P1-R5] also say ..." -> "Reviewers also say ..."; a leading product ID becomes "The product".
    s = _LEAD_CITES.sub(lambda m: "Reviewers " if all("-R" in x for x in re.findall(r"[A-Z]\d+(?:-R\d+)?", m.group()))
                        else "The product ", s)
    s = CITE.sub("", s)
    return re.sub(r"\s+([.,;:!?])", r"\1", re.sub(r"\s{2,}", " ", s)).strip()


def is_filler(sentence: str) -> bool:
    plain = strip_citations(sentence)
    return len(plain.split()) < 5 or bool(FILLER_SENT.match(plain)) and not NUM.search(plain)


class NLIScorer:
    """Entailment probability with a small cross-encoder NLI model (runs on CPU)."""

    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device="cpu", max_length=512)
        labels = {v.lower(): k for k, v in self.model.model.config.id2label.items()}
        self.entail = labels["entailment"]

    def entailment(self, pairs: list[tuple[str, str]]) -> list[float]:
        import numpy as np

        if not pairs:
            return []
        logits = np.asarray(self.model.predict(pairs, batch_size=16))
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = e / e.sum(axis=1, keepdims=True)
        return probs[:, self.entail].tolist()


def _numbers_ok(claim: str, sources: list[str]) -> bool:
    for n in NUM.findall(claim):
        digits = re.search(r"\d[\d,]*(?:\.\d+)?", n).group().replace(",", "")  # "4.35/5" -> "4.35", "16,118" -> "16118"
        pat = re.compile(rf"(?<![\d.]){re.escape(digits)}(?!\d)")
        if not any(pat.search(s.replace(",", "")) for s in sources):
            return False
    return True


def _chunks(text: str, size: int = 900) -> list[str]:
    """Long sources (full ingredient lists) are checked piece by piece so nothing falls off the NLI window."""
    if len(text) <= size:
        return [text]
    head = text[:300]
    return [text[i:i + size] for i in range(0, len(text), size - 150)] + [head]


FRAMING = re.compile(r"\b(i (would )?(recommend|suggest)|another (good )?option( is)?|you (might|could) (try|like|consider)|"
                     r"consider|try|lastly|finally|also|is (also )?a (good|great|nice) (choice|option|pick)|"
                     r"would be a (good|great) (choice|option)|is worth (trying|a look)|the|a|an|by|and|for you)\b", re.I)
# Capitalised placeholders from the prompt's format example ("for PRODUCT TYPE") mean the model copied the template.
PLACEHOLDER = re.compile(r"\b(?:PRODUCT (?:NAME|TYPE)|SKIN TYPE|WHAT THEY SAID|DIRECT ANSWER|A DIFFERENT POINT|BRAND|PRICE|"
                         r"TAG|INGREDIENT|FUNCTION|LIMIT)\b")
TAGGED = re.compile(r"\bis tagged (.+?)\s*$", re.I)


def _tags_ok(plain: str, texts: list[str]) -> bool:
    """'X is tagged A, B' must only list tags that are on a cited product card (checked word for word)."""
    m = TAGGED.search(plain.rstrip(". "))
    cards = [t.split("Tags:", 1)[1].split(".", 1)[0].lower() for t in texts if "Tags:" in t]
    if not m or not cards:
        return True
    norm = lambda x: re.sub(r"\s+", " ", re.sub(r"good for:?", "", x.lower())).strip()
    wanted = [norm(x) for x in re.split(r",|\band\b", m.group(1)) if norm(x)]
    return all(any(w in norm(c) for c in cards) for w in wanted)


PRONOUN_START = re.compile(r"^(it|this|they|these|its|it's)\b", re.I)


_SEG_SPLIT = re.compile(r",|;|\band\b|\bwith\b|\bat\b|\bfor\b(?= \$)")
_SEG_LEAD = re.compile(r"^(it'?s|it is|is|are|has|have|was|tagged|is tagged|are tagged|costs?|priced at|is priced at|a|an|the|"
                       r"which|that|also|both|rated|by)\b\s*", re.I)
_NORM = re.compile(r"[^a-z0-9$.%/+ ]")


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", _NORM.sub(" ", t.lower().replace("**", ""))).strip()


def _literal_support(plain: str, texts: list[str]) -> bool:
    """A sentence that only strings together facts copied from a product card (name, brand, price, tags) is
    supported if every piece literally appears in the cited source. NLI models struggle with such lists."""
    hay = " ".join(_norm(t) for t in texts)
    segs = []
    for seg in _SEG_SPLIT.split(plain.rstrip(".")):
        seg = _norm(seg)
        for _ in range(3):
            seg = _SEG_LEAD.sub("", seg).strip()
        if len(seg) >= 3:
            segs.append(seg)
    if len(segs) < 2:
        return False
    return all(seg in hay for seg in segs)


def _is_mention(plain: str, sources: dict[str, str], candidates: list[str]) -> str | None:
    """'I recommend the X by Y.' only claims that X exists in the sources. Supported if a source names X."""
    rest = FRAMING.sub(" ", plain.lower())
    for sid in candidates:
        title = sources[sid].split(".")[0].lower()           # product cards start with "<name> by <brand>"
        name = title.split(" by ")[0].strip()
        if len(name) >= 6 and name in plain.lower():
            leftover = [w for w in re.findall(r"[a-z0-9$.%/]+", rest.replace(name, " ")) if len(w) > 2]
            brand = title.split(" by ")[1].strip() if " by " in title else ""
            leftover = [w for w in leftover if w not in brand.split()]
            if len(leftover) <= 1:
                return sid
    return None


def verify(answer: str, sources: dict[str, str], scorer, threshold: float = 0.5, repair: bool = True) -> Verdict:
    """sources: id -> text. scorer: object with .entailment(pairs) -> list[float] (None disables NLI)."""
    v = Verdict(answer=answer)
    kept_lines = []
    seen_claims: set[str] = set()
    for line in split_lines(answer):
        line_cites = [c for c in (parse_citations(" ".join(line))) if c in sources]
        kept, dropped_prev = [], False
        line_products: list[str] = []   # products this bullet is already about (from its supported sentences)
        for sent in line:
            own = parse_citations(sent)
            v.invalid_citations += [c for c in own if c not in sources]
            cited = [c for c in own if c in sources] or ([] if own else line_cites)
            plain = strip_citations(sent)
            if not plain:
                continue
            if not own and is_filler(sent):
                kept.append(plain)
                continue
            key = re.sub(r"\W+", " ", plain.lower()).strip()
            if key in seen_claims:      # the model repeated itself: keep the first copy only
                continue
            seen_claims.add(key)
            claim = Claim(text=plain, cited=list(cited))
            # Review citations also bring in their product's card (a price cited with a review is still checkable).
            expanded = list(cited) + [c.split("-R")[0] for c in cited if "-R" in c and c.split("-R")[0] in sources]
            if cited:
                candidates = list(dict.fromkeys(expanded))
            elif repair and line_products:   # an uncited sentence in a bullet about product X is only checked against X
                candidates = [sid for sid in sources if sid.split("-R")[0] in line_products]
            else:
                candidates = list(sources) if repair else []
            mention = _is_mention(plain, sources, candidates) if candidates else None
            if dropped_prev and PRONOUN_START.match(plain):
                claim.reason = "depends on a removed sentence"
            elif PLACEHOLDER.search(plain):
                claim.reason = "copied a placeholder from the format example"
            elif candidates and not _tags_ok(plain, [sources[c] for c in candidates]):
                claim.reason = "lists a tag that is not on the product card"
            elif mention:
                claim.supported, claim.score, claim.reason = True, 1.0, "product named in source"
                if not claim.cited:
                    claim.cited, claim.repaired = [mention], True
            elif candidates and _literal_support(plain, [sources[c] for c in candidates]):
                claim.supported, claim.score, claim.reason = True, 1.0, "every fact copied verbatim from source"
            elif not candidates:
                claim.reason = "no citation"
            elif scorer is None:
                claim.supported, claim.score, claim.reason = bool(cited), 1.0 if cited else 0.0, "nli disabled"
            else:
                pairs, owners = [], []
                for sid in candidates:
                    for ch in _chunks(sources[sid]):
                        pairs.append((ch, plain))
                        owners.append(sid)
                scores = scorer.entailment(pairs)
                best: dict[str, float] = {}
                for sid, sc in zip(owners, scores):
                    best[sid] = max(best.get(sid, 0.0), sc)
                top = max(best, key=best.get)
                claim.score = best[top]
                if claim.score >= threshold:
                    claim.supported = True
                    if not claim.cited or top not in claim.cited:
                        claim.cited = list(dict.fromkeys(claim.cited + [top])) if claim.cited else [top]
                        claim.repaired = not cited
                else:
                    claim.reason = f"not supported (entailment {claim.score:.2f})"
            if claim.supported and not _numbers_ok(plain, [sources[c] for c in candidates or claim.cited]):
                claim.supported, claim.reason = False, "number not found in cited source"
            v.claims.append(claim)
            dropped_prev = not claim.supported
            if claim.supported:
                line_products += [c.split("-R")[0] for c in claim.cited if c.startswith("P")]
                tag = "".join(f"[{c}]" for c in claim.cited)
                kept.append(re.sub(r"([.!?])?$", lambda m: f" {tag}{m.group(1) or '.'}", plain, count=1))
        if any("[" in k for k in kept):
            kept_lines.append(("- " if len(kept) else "") + " ".join(kept))
    v.answer = "\n".join(kept_lines)
    return v
