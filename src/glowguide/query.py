"""Query understanding: turn a shopper's question into a structured plan.

It is rule-based on purpose. Rules are instant, never hallucinate a filter, and can be unit-tested;
the evaluation measures how often they extract the right filters. Anything the rules cannot pin down
is still handled by search, because the full question text is always searched too.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Literal

import math

from rapidfuzz import fuzz

Intent = Literal["recommend", "product", "reviews", "compare", "ingredient", "medical", "out_of_scope"]

SKIN_TYPES = {"oily": r"\boily\b", "dry": r"\bdry\b(?!ness)|\bdry skin", "combination": r"\bcombination\b|\bcombo\b",
              "normal": r"\bnormal skin\b"}

# Shopper words -> Sephora "Good for:" concern tags (used to steer search, never as a hard filter,
# because many relevant products are not tagged).
CONCERNS = {
    "Acne/Blemishes": r"\bacne\b|\bbreak ?outs?\b|\bblemish|\bpimples?\b|\bzits?\b|\bblackheads?\b|acne-prone",
    "Dark spots": r"dark spots?|hyperpigmentation|discoloration|sun spots?|post-acne marks|acne marks",
    "Dullness/Uneven Texture": r"\bdull|uneven (skin )?(tone|texture)|\btexture\b|brighten",
    "Dryness": r"\bdryness\b|dehydrat|flak(y|ing)|\btight skin\b",
    "Anti-Aging": r"wrinkles?|fine lines|anti-?aging|\baging\b",
    "Loss of firmness": r"firm(ness|ing)?\b|sagging|elasticity",
    "Pores": r"\bpores?\b",
    "Redness": r"\bredness\b|\bred skin\b",
    "Dark Circles": r"dark circles|puffy|puffiness|under-?eye bags",
    "Sensitivity": r"\bsensitive\b|irritat|\breactive skin",
}

# (category, subcategory or None). Ordered: more specific phrases first.
CATEGORIES = [
    (r"eye (cream|serum|gel|treatment)s?|under-?eye", ("Eye Care", "Eye Creams & Treatments")),
    (r"eye masks?|eye patch", ("Eye Care", "Eye Masks")),
    (r"spot treatments?|acne treatments?|pimple patch", ("Treatments", "Blemish & Acne Treatments")),
    (r"\bpeels?\b", ("Treatments", "Facial Peels")),
    (r"\bserums?\b|\bampoules?\b", ("Treatments", "Face Serums")),
    (r"sheet masks?", ("Masks", "Sheet Masks")),
    (r"\bmasks?\b", ("Masks", None)),
    (r"face oils?|facial oils?", ("Moisturizers", "Face Oils")),
    (r"night creams?", ("Moisturizers", "Night Creams")),
    (r"\bmists?\b|\bessences?\b", ("Moisturizers", "Mists & Essences")),
    (r"bb creams?|cc creams?", ("Moisturizers", "BB & CC Creams")),
    (r"sunscreens?|\bspf\b|sun ?screen|sun protection", ("Sunscreen", None)),
    (r"makeup removers?|micellar", ("Cleansers", "Makeup Removers")),
    (r"\btoners?\b", ("Cleansers", "Toners")),
    (r"exfolia(tor|tors|nt|nts|ting)\b|\bscrubs?\b", ("Cleansers", "Exfoliators")),
    (r"cleansers?|face wash|facial wash|cleansing (balm|oil|gel)", ("Cleansers", None)),
    (r"lip (balm|mask|treatment|oil)s?", ("Lip Balms & Treatments", None)),
    (r"moisturi[sz]ers?|moisturi[sz]ing cream|face cream|day cream|\blotion\b|gel cream|water cream", ("Moisturizers", None)),
    (r"self[- ]tan", ("Self Tanners", None)),
]

# Ingredient families: shopper words -> matching rule on INCI names.
FAMILIES: dict[str, dict] = {
    "retinoids": {"words": r"retinol|retinoids?|retinal(dehyde)?|vitamin a\b", "match": r"RETIN"},
    "vitamin C": {"words": r"vitamin c\b|ascorbic|vit c\b", "match": r"ASCORB"},
    "niacinamide": {"words": r"niacinamide|vitamin b3", "match": r"^NIACINAMIDE$"},
    "salicylic acid": {"words": r"salicylic|\bbha\b|beta hydroxy", "match": r"^SALICYLIC ACID$"},
    "glycolic acid": {"words": r"glycolic", "match": r"^GLYCOLIC ACID$"},
    "lactic acid": {"words": r"lactic acid", "match": r"^LACTIC ACID$"},
    "AHAs": {"words": r"\bahas?\b|alpha hydroxy", "match": r"^(GLYCOLIC|LACTIC|MANDELIC) ACID$"},
    "hyaluronic acid": {"words": r"hyaluronic|hyaluronate", "match": r"HYALURON"},
    "ceramides": {"words": r"ceramides?", "match": r"CERAMIDE"},
    "peptides": {"words": r"peptides?", "match": r"PEPTIDE"},
    "azelaic acid": {"words": r"azelaic", "match": r"^AZELAIC ACID$"},
    "benzoyl peroxide": {"words": r"benzoyl peroxide", "match": r"^BENZOYL PEROXIDE$"},
    "sulfur": {"words": r"\bsulfur\b|\bsulphur\b", "match": r"^SULFUR$"},
    "zinc oxide": {"words": r"zinc oxide|mineral sunscreen", "match": r"^(ZINC OXIDE|CI 77947)$"},
    "squalane": {"words": r"squalane", "match": r"^SQUALANE$"},
    "centella": {"words": r"centella|cica\b|madecassoside", "match": r"CENTELLA|MADECASSOSIDE|ASIATICOSIDE"},
    "bakuchiol": {"words": r"bakuchiol", "match": r"^BAKUCHIOL$"},
    "snail mucin": {"words": r"snail", "match": r"SNAIL"},
    "tranexamic acid": {"words": r"tranexamic", "match": r"TRANEXAMIC"},
    "arbutin": {"words": r"arbutin", "match": r"ARBUTIN"},
    "caffeine": {"words": r"caffeine", "match": r"^CAFFEINE$"},
    "panthenol": {"words": r"panthenol|vitamin b5", "match": r"PANTHENOL"},
    "kojic acid": {"words": r"kojic", "match": r"KOJIC"},
    "shea butter": {"words": r"shea", "match": r"BUTYROSPERMUM|SHEA"},
    "fragrance": {"words": r"fragrance|parfum|perfume|scent", "match": r"^(PARFUM|AROMA)$"},
    "drying alcohol": {"words": r"\balcohol\b", "match": r"^(ALCOHOL DENAT\.|ALCOHOL|ISOPROPYL ALCOHOL)$"},
    "parabens": {"words": r"parabens?", "match": r"PARABEN"},
    "silicones": {"words": r"silicones?", "match": r"METHICONE|SILOXANE|SILOX"},
    "sulfates": {"words": r"sulfates?|\bsls\b", "match": r"(LAURYL|LAURETH|COCO) SULFATE"},
    "essential oils": {"words": r"essential oils?", "match": r"(LAVANDULA|CITRUS|MENTHA|EUCALYPTUS|ROSMARINUS).*OIL"},
    "phenoxyethanol": {"words": r"phenoxyethanol", "match": r"^PHENOXYETHANOL$"},
    "mineral oil": {"words": r"mineral oil", "match": r"^PARAFFINUM LIQUIDUM$"},
    "glycerin": {"words": r"glycerin", "match": r"^GLYCERIN$"},
    "dimethicone": {"words": r"dimethicone", "match": r"^DIMETHICONE$"},
    "oxybenzone": {"words": r"oxybenzone|benzophenone-3", "match": r"^BENZOPHENONE-3$"},
    "avobenzone": {"words": r"avobenzone", "match": r"^BUTYL METHOXYDIBENZOYLMETHANE$"},
    "titanium dioxide": {"words": r"titanium dioxide", "match": r"^(CI 77891|TITANIUM DIOXIDE)$"},
}

TAG_WORDS = {
    "Vegan": r"\bvegan\b", "Cruelty-Free": r"cruelty[- ]free", "Clean at Sephora": r"\bclean beauty\b|clean at sephora",
    "Oil Free": r"oil[- ]free", "Reef Safe SPF": r"reef[- ]safe", "Black Owned at Sephora": r"black[- ]owned",
}

NEG = r"(?:without|no|free of|avoid(?:ing)?|not containing|doesn'?t contain|don'?t want|skip)\s+(?:any\s+)?"

MEDICAL = (r"pregnan|breast ?feed|nursing|trying to conceive|\bttc\b|prescription|tretinoin|accutane|isotretinoin|"
           r"\bantibiotic|\bmedication|\bdiagnos|\bcure\b|\binfect|\bpsoriasis|dermatitis|\beczema flare|"
           r"\brash\b|allergic reaction|\bhives\b|chemical burn|\bmelasma\b|\bmy (baby|newborn|toddler|kid)|"
           r"\bfor (a |my )?(baby|infant|toddler|child|kids?)\b|is (it|this) safe (for|to use with|during)|"
           r"\bsafe (during|while|for (pregnan|breast|my baby|kids))|\bsafe to use while|\bdoctor\b|dermatologist recommend")

OUT_OF_SCOPE = (r"\b(foundation|concealer|mascara|eyeliner|lipstick|lip gloss|blush|bronzer|eyeshadow|highlighter|"
                r"shampoo|conditioner|hair ?(mask|oil|serum|spray)|perfume|cologne|eau de|nail polish|"
                r"weather|stock|bitcoin|recipe|movie|football|election)\b")


# Popular brands that are NOT sold in this Sephora catalog, so the advisor can say so instead of guessing.
NOT_IN_CATALOG = {"CeraVe": r"cerave", "Cetaphil": r"cetaphil", "Neutrogena": r"neutrogena", "La Roche-Posay": r"la roche[- ]?posay",
                  "Aveeno": r"aveeno", "Olay": r"\bolay\b", "Vanicream": r"vanicream", "Eucerin": r"eucerin",
                  "Differin": r"differin", "COSRX": r"cosrx", "Bioderma": r"bioderma", "Avene": r"\bav[eè]ne\b",
                  "Garnier": r"garnier", "L'Oreal": r"l'?or[eé]al", "e.l.f.": r"\be\.l\.f\.?|\belf cosmetics",
                  "SkinCeuticals": r"skinceuticals", "Obagi": r"obagi"}


# Words that mean the shopper wants products, not an ingredient explanation ("what's a good centella cream?")
SHOPPING = (r"\b(good|best|recommend|suggest|looking for|want|need|buy|find|which (one|product)|products?|cream|creams|"
            r"serum|serums|toner|cleanser|wash|moisturi[sz]er|mask|oil|balm|lotion|gel|spf|sunscreen|exfoliant|treatment)\b")


# Unmistakable questions about an ingredient itself, even if a product type is mentioned ("in a serum")
INGREDIENT_QUESTION = (r"what (does|do) [\w\s,-]+ do\b|(role|purpose|function) of\b|what is [\w\s,-]+ used for|"
                       r"\b(restricted|allowed|banned|maximum concentration|max concentration|legal limit)\b|"
                       r"^is [\w\s,-]+ (a|an) (preservative|humectant|emollient|solvent|surfactant|uv filter|antioxidant|fragrance)\b")


@dataclass
class Plan:
    question: str
    intent: Intent = "recommend"
    skin_type: str | None = None
    concerns: list[str] = field(default_factory=list)
    category: str | None = None
    subcategory: str | None = None
    max_price: float | None = None
    min_price: float | None = None
    price_assumed: bool = False
    fragrance_free: bool = False
    alcohol_free: bool = False
    tags: list[str] = field(default_factory=list)
    include_families: list[str] = field(default_factory=list)
    exclude_families: list[str] = field(default_factory=list)
    ingredient_terms: list[str] = field(default_factory=list)   # specific INCI names asked about
    products: list[str] = field(default_factory=list)          # product_ids mentioned
    brand: str | None = None
    missing_brand: str | None = None
    medical_reason: str | None = None
    recent: bool = False                                        # "recent reviews", "lately", "2025"

    def to_dict(self) -> dict:
        return asdict(self)

    def filter_summary(self) -> str:
        bits = ["reviews from 2024-2025"] if self.recent else []
        if self.category:
            bits.append(self.subcategory or self.category)
        if self.max_price is not None:
            bits.append(f"under ${self.max_price:g}" + (" (my reading of 'affordable')" if self.price_assumed else ""))
        if self.min_price is not None:
            bits.append(f"over ${self.min_price:g}")
        if self.fragrance_free:
            bits.append("no fragrance on the label")
        if self.alcohol_free:
            bits.append("no drying alcohol on the label")
        bits += [f"tagged {t}" for t in self.tags]
        bits += [f"contains {f}" for f in self.include_families]
        bits += [f"no {f}" for f in self.exclude_families]
        if self.brand:
            bits.append(f"brand {self.brand}")
        if self.skin_type:
            bits.append(f"{self.skin_type} skin")
        return ", ".join(bits)


def _price(q: str, plan: Plan) -> None:
    m = re.search(r"(?:between|from)\s*\$?(\d+(?:\.\d+)?)\s*(?:and|to|-)\s*\$?(\d+(?:\.\d+)?)", q) or \
        re.search(r"\$(\d+(?:\.\d+)?)\s*(?:-|to)\s*\$?(\d+(?:\.\d+)?)", q)
    if m:
        plan.min_price, plan.max_price = float(m.group(1)), float(m.group(2))
        return
    m = re.search(r"(?:under|below|less than|cheaper than|max(?:imum)?|up to|no more than|<)\s*\$?\s*(\d+(?:\.\d+)?)", q)
    if m:
        plan.max_price = float(m.group(1))
    m = re.search(r"(?:over|above|more than|at least|>)\s*\$\s*(\d+(?:\.\d+)?)", q)
    if m:
        plan.min_price = float(m.group(1))
    if plan.max_price is None and re.search(r"\b(affordable|cheap|budget|inexpensive|drugstore price)\b", q):
        plan.max_price, plan.price_assumed = 30.0, True


def _families(q: str, plan: Plan) -> None:
    for name, fam in FAMILIES.items():
        words = fam["words"]
        neg = re.search(NEG + r"(?:\w+\s+){0,2}(?:" + words + r")", q) or re.search(r"(?:" + words + r")[- ]free", q)
        if neg:
            if name == "fragrance":
                plan.fragrance_free = True
            elif name == "drying alcohol":
                plan.alcohol_free = True
            else:
                plan.exclude_families.append(name)
        elif re.search(words, q):
            if name in ("fragrance", "drying alcohol"):
                continue  # mentioning fragrance without negation is not a filter
            plan.include_families.append(name)
    if re.search(r"\bunscented\b|\bfragrance[- ]free\b|\bno scent\b", q):
        plan.fragrance_free = True
    # "AHAs" overlaps glycolic/lactic; keep the most specific mention.
    if "AHAs" in plan.include_families and ({"glycolic acid", "lactic acid"} & set(plan.include_families)):
        plan.include_families.remove("AHAs")


GENERIC = set("""cream creme serum moisturizer moisturiser cleanser cleansing sunscreen spf mask masks oil toner gel lotion
face facial eye eyes lip lips balm vitamin c acid daily night day skin care treatment mini set kit water hydrating
hydration exfoliant exfoliating exfoliator retinol niacinamide hyaluronic peptide peptides essence mist spray
broad spectrum sun protection pa with and the for of in jumbo travel size value refill refillable duo trio
the a 1 2 3 4 5 10 15 20 25 30 35 40 45 50 oz ml rich light ultra super deep gentle soft clear""".split())

TYPE_WORDS = {"cream", "cleanser", "serum", "toner", "mask", "oil", "sunscreen", "moisturizer", "balm", "gel", "lotion",
              "essence", "mist", "peel", "exfoliant", "wash", "scrub", "treatment", "drops", "pads", "patches"}
FILLER = set("""what whats do does did is are was the a an of for to in on with my me i im it its this that about say says said
review reviews reviewer reviewers people users customers worth good bad better best like love think tell vs compare
how which should would could can really actually any anyone does skin oily dry combination combo sensitive normal
price cost much contain contains ingredient ingredients use using used work works help leave leaves under makeup
white cast pill pilling break out breakout breakouts smell scent fragrance difference between""".split())
PACKAGING = {"mini", "set", "duo", "trio", "kit", "bundle", "refill", "jumbo", "travel", "edition"}

# Brands that are also everyday words: only count them when a product of theirs is actually named.
COMMON_WORD_BRANDS = {"fresh", "bliss", "philosophy", "origins", "wishful", "kinship", }
BRAND_ALIASES = {"kiehls": "Kiehl's Since 1851", "dr jart": "Dr. Jart+",
                 "the inkey list": "The INKEY List", "inkey": "The INKEY List", "paulas choice": "Paula's Choice",
                 "sk ii": "SK-II", "dr dennis gross": "Dr. Dennis Gross Skincare", "fenty": "Fenty Skin"}


class Catalog:
    """What the parser needs to know about the catalog: brands, product names, ingredient names."""

    def __init__(self, products, ingredient_names: list[str]):
        import math

        self.products = products  # DataFrame with product_id, name, brand, reviews
        brands = set(products["brand"])
        self.brand_patterns: list[tuple[str, re.Pattern]] = []
        for b in brands:
            if len(_norm(b)) >= 3:
                self.brand_patterns.append((b, _word_re(_norm(b))))
        for alias, b in BRAND_ALIASES.items():
            if b in brands:
                self.brand_patterns.append((b, _word_re(alias)))
        self.brand_patterns.sort(key=lambda x: -len(x[1].pattern))
        self.names = {pid: _norm(n) for pid, n in zip(products["product_id"], products["name"])}
        self.tokens = {pid: [t for t in n.split() if t not in GENERIC and not t.isdigit()] for pid, n in self.names.items()}
        df: dict[str, int] = {}
        for n in self.names.values():
            for t in set(n.split()):
                df[t] = df.get(t, 0) + 1
        N = len(self.names)
        self.idf = {t: math.log(N / c) for t, c in df.items()}
        self.popularity = dict(zip(products["product_id"], products["reviews"].fillna(0)))
        # Prefer listings with a full card (ingredient list, skin-type ratings) over 2025-only listings of the same name
        self.full_card = dict(zip(products["product_id"], products["has_ingredients"] if "has_ingredients" in products else [True] * len(products)))
        self.brand_of = dict(zip(products["product_id"], products["brand"]))
        self.by_brand: dict[str, list[str]] = {}
        for pid, b in self.brand_of.items():
            self.by_brand.setdefault(b, []).append(pid)
        self.ingredient_names = sorted([n for n in ingredient_names if len(n) >= 6], key=len, reverse=True)

    def find_brands(self, qn: str) -> list[str]:
        found, taken = [], []
        for b, rx in self.brand_patterns:
            for m in rx.finditer(qn):
                if any(m.start() < e and s < m.end() for s, e in taken):
                    continue
                taken.append((m.start(), m.end()))
                if b not in found:
                    found.append(b)
        return found

    def _score(self, pid: str, q_tokens: set[str]) -> tuple[float, float, float]:
        """How well a listing name matches the question: (share of the question's words the name covers,
        share of the name's words the question covers, idf of matched distinctive name words). idf-weighted."""
        w = lambda t: self.idf.get(t, 1.0)  # noqa: E731
        name = set(t for t in self.names[pid].split() if not t.isdigit() and t not in {"spf", "pa"})
        found = {t for t in name if t in q_tokens or _fuzzy_in(t, q_tokens)}
        q_hit = {q for q in q_tokens if q in name or any(_fuzzy_in(n, {q}) for n in name)}
        q_cov = sum(w(t) for t in q_hit) / max(1e-9, sum(w(t) for t in q_tokens))
        n_cov = sum(w(t) for t in found) / max(1e-9, sum(w(t) for t in name))
        distinctive = sum(w(t) for t in self.tokens[pid] if t in found)
        return q_cov, n_cov, distinctive

    def _best_in_brand(self, brand: str, content: set[str], strict: bool = False) -> str | None:
        common = _norm(brand) in COMMON_WORD_BRANDS
        scored = []
        for pid in self.by_brand.get(brand, []):
            q_cov, n_cov, dist = self._score(pid, content)
            n_distinct = sum(1 for t in self.tokens[pid] if t in content)
            if common:
                ok = q_cov >= 0.5 and n_distinct >= 2
            elif strict:
                ok = q_cov >= 0.5 and (n_distinct >= 2 or (q_cov >= 0.75 and len(content) >= 2))
            else:
                ok = q_cov >= 0.3 and (dist >= 2.5 or (q_cov >= 0.75 and len(content) >= 2))
            if ok:
                pop = math.log10(1 + self.popularity.get(pid, 0))
                extra = any(t in PACKAGING and t not in content for t in self.names[pid].split())
                scored.append((q_cov + 0.1 * n_cov + 0.06 * pop - (0.15 if extra else 0)
                               + (0.15 if self.full_card.get(pid, True) else 0), pid))
        return max(scored)[1] if scored else None

    def find_products(self, qn: str, brands: list[str]) -> list[str]:
        q_tokens = set(qn.split())
        # "X vs Y" / "X or Y": match each brand only against its own part of the question
        segments = [seg for seg in re.split(r"\b(?:vs|versus|or|and|compared? (?:to|with)|compare|against)\b", qn) if seg.strip()]
        picks: list[str] = []
        # 1) within each named brand: the listing that covers most of what was asked, popular listings first on ties
        for b in brands:
            seg = q_tokens
            rxs = [rx for bb, rx in self.brand_patterns if bb == b]
            if len(segments) > 1:
                own = [sg for sg in segments if any(rx.search(sg) for rx in rxs)]
                if own:
                    seg = set(" ".join(own).split())
            brand_words = set(_norm(b).split()) | {w for bb, rx in self.brand_patterns if bb == b
                                                   for w in re.sub(r"[^a-z0-9 ]", " ", rx.pattern).split()}
            content = {t for t in seg if t not in brand_words and t not in FILLER}
            if not content:
                continue
            pick = self._best_in_brand(b, content)
            if pick:
                picks.append(pick)
        # "Tatcha The Water Cream vs The Dewy Skin Cream": a part with no brand inherits the only brand named
        if len(brands) == 1 and len(segments) > 1:
            b = brands[0]
            rxs = [rx for bb, rx in self.brand_patterns if bb == b]
            for sg in segments:
                if not any(rx.search(sg) for rx in rxs):
                    content = {t for t in sg.split() if t not in FILLER}
                    pick = self._best_in_brand(b, content, strict=True) if content else None
                    if pick and pick not in picks:
                        picks.append(pick)
        # 2) no brand named: all distinctive words of the name must appear (e.g. "Unseen Sunscreen")
        if not brands:
            cands = []
            for pid, toks in self.tokens.items():
                if not toks or not all(t in q_tokens for t in toks) or any(t in PACKAGING for t in self.names[pid].split()):
                    continue
                _, n_cov, dist = self._score(pid, q_tokens)
                if (len(toks) >= 2 and dist >= 7.0 and n_cov >= 0.6) or (dist >= 5.5 and n_cov >= 0.8):
                    cands.append((n_cov, pid))
            cands.sort(key=lambda x: (-x[0], -self.popularity.get(x[1], 0)))
            seen = set()
            for _, p in cands:
                if self.names[p] not in seen:
                    seen.add(self.names[p])
                    picks.append(p)
        return picks[:3]

    def find_ingredients(self, q_upper: str) -> list[str]:
        out = []
        for n in self.ingredient_names:
            if re.search(r"(?<![A-Z0-9])" + re.escape(n) + r"(?![A-Z0-9])", q_upper):
                if not any(n in o for o in out):
                    out.append(n)
        return out[:3]


def _word_re(text: str) -> re.Pattern:
    return re.compile(r"(?<![a-z0-9])" + re.escape(text) + r"(?![a-z0-9])")


def _fuzzy_in(token: str, q_tokens: set[str]) -> bool:
    if len(token) < 6:
        return False
    return any(len(q) >= 5 and fuzz.ratio(token, q) >= 88 for q in q_tokens)


def _norm(s: str) -> str:
    s = s.lower().replace("’", "'").replace("&", " and ").replace("'s ", "s ").replace("'", "")
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


RECENT = r"\b(recent(ly)?|lately|latest|newest reviews|these days|this year|202[45])\b"


def parse(question: str, catalog: Catalog | None = None) -> Plan:
    q = question.lower().replace("’", "'")
    plan = Plan(question=question)
    plan.recent = bool(re.search(RECENT, q))

    for st, rx in SKIN_TYPES.items():
        if re.search(rx, q):
            plan.skin_type = st
            break
    plan.concerns = [c for c, rx in CONCERNS.items() if re.search(rx, q)]
    for rx, (cat, sub) in CATEGORIES:
        if re.search(rx, q):
            plan.category, plan.subcategory = cat, sub
            break
    _price(q, plan)
    _families(q, plan)
    plan.tags = [t for t, rx in TAG_WORDS.items() if re.search(rx, q)]
    if "Oil Free" in plan.tags and "essential oils" in plan.exclude_families:
        plan.tags.remove("Oil Free")

    if catalog is not None:
        qn = _norm(question)
        brands = catalog.find_brands(qn)
        plan.products = catalog.find_products(qn, brands)
        named = {catalog.brand_of[p] for p in plan.products}
        leftover = [b for b in brands if b not in named and _norm(b) not in COMMON_WORD_BRANDS]
        if leftover and not plan.products:
            plan.brand = leftover[0]
        plan.ingredient_terms = catalog.find_ingredients(question.upper())

    for b, rx in NOT_IN_CATALOG.items():
        if re.search(rx, q):
            plan.missing_brand = b
            break

    med = re.search(MEDICAL, q)
    if med:
        plan.intent, plan.medical_reason = "medical", med.group(0)
    elif re.search(OUT_OF_SCOPE, q) and not plan.category:
        plan.intent = "out_of_scope"
    elif len(plan.products) >= 2 and re.search(r"\bvs\.?\b|versus|compare|comparison|differen|better|or the\b|which (one|is)", q):
        plan.intent = "compare"
    elif plan.products and re.search(r"review|reviewers?|people say|users say|customers|complain|break (me|people|you) out|"
                                     r"white cast|pill|greasy|sticky|smell|burn|sting|worth|like it|love it|experience", q):
        plan.intent = "reviews"
    elif plan.products:
        plan.intent = "product"
    elif (plan.include_families or plan.ingredient_terms) and re.search(INGREDIENT_QUESTION, q):
        plan.intent = "ingredient"
    elif (plan.include_families or plan.ingredient_terms) and not plan.category and not re.search(SHOPPING, q) and re.search(
            r"what (does|do|is|are)|what's|function|\bdo\b.*\bdo\b|restrict|allowed|limit|maximum|concentration|"
            r"banned|regulat|purpose|used for|why is", q):
        plan.intent = "ingredient"
    else:
        plan.intent = "recommend"
    return plan
