"""
grammar.py — Deterministic constructed-language ("Ilvaric") engine for the
Rosetta Forge challenge.

The whole point of the challenge is that this language does not exist anywhere
in the world: every root, affix and rule is generated procedurally from a fixed
seed. There is no source corpus to memorise. A solver must INDUCE the grammar
from a parallel English<->Ilvaric corpus and then translate unseen sentences.

Public interface used by the pipeline:
    build_language(seed)                -> lang dict
    render_english(meaning, lang)       -> str
    render_conlang(meaning, lang)       -> str
    enumerate_meanings(lang, ...)       -> iterator of meaning dicts
    comp_holdout(meaning)               -> bool   (compositional test split)

A "meaning" is a plain dict describing one simple clause:
    {
      "subject": {"root": <concept>, "adjs": [..], "number": "sg"|"pl",
                  "definite": bool, "numeral": None|int},
      "object" : same-or-None,
      "verb"   : {"root": <concept>, "tense": "pres"|"past"|"fut",
                  "neg": bool},
    }
Everything downstream is a deterministic function of the meaning + language.
"""

import random

# ----------------------------------------------------------------------------
# Fixed vocabulary of English *concepts*. We deliberately pick words with
# regular English morphology so the English side is unambiguous and clean.
# ----------------------------------------------------------------------------
NOUNS = [
    "cat", "dog", "bird", "fish", "horse", "wolf_animal", "goat", "duck",
    "tree", "stone", "river", "hill", "road", "house", "boat", "field",
    "hunter", "farmer", "singer", "trader", "guard", "child_person", "king",
    "sailor", "cloud", "flower", "star", "gate", "bridge", "lamp",
]
# english surface forms for nouns whose concept name is disambiguated above
NOUN_SURFACE = {
    "wolf_animal": ("wolf", "wolves"),   # (singular, plural) explicit
    "child_person": ("child", "children"),
}

ADJ_SIZE = ["big", "small", "old", "young", "tall"]
ADJ_COLOR = ["red", "blue", "green", "dark", "pale"]

# verbs: concept -> (transitive?, past form, third-singular present form, bare)
VERBS = {
    "chase":  (True,  "chased",  "chases",  "chase"),
    "watch":  (True,  "watched", "watches", "watch"),
    "follow": (True,  "followed","follows", "follow"),
    "carry":  (True,  "carried", "carries", "carry"),
    "guard_v":(True,  "guarded", "guards",  "guard"),
    "find":   (True,  "found",   "finds",   "find"),
    "call":   (True,  "called",  "calls",   "call"),
    "push":   (True,  "pushed",  "pushes",  "push"),
    "sleep":  (False, "slept",   "sleeps",  "sleep"),
    "run":    (False, "ran",     "runs",    "run"),
    "sing":   (False, "sang",    "sings",   "sing"),
    "fall":   (False, "fell",    "falls",   "fall"),
    "wait":   (False, "waited",  "waits",   "wait"),
    "arrive": (False, "arrived", "arrives", "arrive"),
}

NUMERAL_WORDS = {2: "two", 3: "three", 4: "four", 5: "five"}

VOWELS = set("aeiou")
BACK = set("aou")     # for a simple 2-way vowel-harmony system
FRONT = set("ei")


# ----------------------------------------------------------------------------
# Language construction (roots + affixes) — deterministic from seed.
# ----------------------------------------------------------------------------
def _syllable(rng):
    onset = rng.choice(list("ptkbdgmnlrsvfz"))
    vowel = rng.choice(list("aeiou"))
    return onset + vowel


def _make_root(rng, nsyl):
    return "".join(_syllable(rng) for _ in range(nsyl))


def build_language(seed):
    rng = random.Random(seed)
    used = set()

    def fresh(nsyl_choices):
        for _ in range(500):
            r = _make_root(rng, rng.choice(nsyl_choices))
            if r not in used and len(r) >= 3:
                used.add(r)
                return r
        raise RuntimeError("root space exhausted")

    lang = {"seed": seed, "roots": {}}
    for concept in NOUNS:
        lang["roots"][("noun", concept)] = fresh([2, 2, 3])
    for concept in ADJ_SIZE + ADJ_COLOR:
        lang["roots"][("adj", concept)] = fresh([2, 2, 3])
    for concept in VERBS:
        lang["roots"][("verb", concept)] = fresh([2, 2, 3])
    for n in NUMERAL_WORDS:
        lang["roots"][("num", n)] = fresh([2])

    # Affixes are FIXED strings; their surface form varies by vowel harmony
    # and glide-insertion sandhi implemented in the gluing helpers below.
    lang["affix"] = {
        "plural": {"front": "en", "back": "on"},   # noun/adj plural suffix
        "objcase": {"front": "ki", "back": "ku"},  # accusative suffix
        "def_prefix": "il",                         # definiteness prefix
        "agr_pl": "im",                             # verb plural-subject suffix
        "neg_pre": "ne", "neg_suf": "a",            # negation circumfix
        "past_pre": "ta", "fut_pre": "wo",          # tense prefixes
    }
    return lang


# ----------------------------------------------------------------------------
# Morphophonology helpers
# ----------------------------------------------------------------------------
def _last_vowel(s):
    for ch in reversed(s):
        if ch in VOWELS:
            return ch
    return "a"


def _harmony(stem):
    return "back" if _last_vowel(stem) in BACK else "front"


def _glue_suffix(stem, suf):
    """Concatenate stem+suffix with glide insertion when two vowels meet."""
    if stem and suf and stem[-1] in VOWELS and suf[0] in VOWELS:
        glide = "w" if suf[0] in BACK else "y"
        return stem + glide + suf
    return stem + suf


def _glue_prefix(pre, stem):
    if pre and stem and pre[-1] in VOWELS and stem[0] in VOWELS:
        glide = "w" if stem[0] in BACK else "y"
        return pre + glide + stem
    return pre + stem


# ----------------------------------------------------------------------------
# English rendering (deterministic, unambiguous surface forms)
# ----------------------------------------------------------------------------
def _noun_surface(concept, number):
    if concept in NOUN_SURFACE:
        sg, pl = NOUN_SURFACE[concept]
        return pl if number == "pl" else sg
    return concept + "s" if number == "pl" else concept


def _english_np(ent):
    words = []
    # determiner / numeral
    if ent["numeral"] is not None:
        if ent["definite"]:
            words.append("the")
        words.append(NUMERAL_WORDS[ent["numeral"]])
    else:
        if ent["definite"]:
            words.append("the")
        elif ent["number"] == "sg":
            words.append("a")
        # bare plural indefinite: no article
    words.extend(ent["adjs"])
    words.append(_noun_surface(ent["root"], ent["number"]))
    return " ".join(words)


def _english_vp(verb, subj_number, has_obj):
    _, past, third_sg, bare = VERBS[verb["root"]]
    t, neg = verb["tense"], verb["neg"]
    if not neg:
        if t == "past":
            v = past
        elif t == "fut":
            v = "will " + bare
        else:  # present
            v = third_sg if subj_number == "sg" else bare
    else:
        if t == "past":
            v = "did not " + bare
        elif t == "fut":
            v = "will not " + bare
        else:
            v = ("does not " if subj_number == "sg" else "do not ") + bare
    return v


def render_english(meaning, lang=None):
    subj = meaning["subject"]
    verb = meaning["verb"]
    obj = meaning["object"]
    s = _english_np(subj)
    v = _english_vp(verb, subj["number"], obj is not None)
    parts = [s, v]
    if obj is not None:
        parts.append(_english_np(obj))
    sent = " ".join(parts)
    return sent[0].upper() + sent[1:] + "."


# ----------------------------------------------------------------------------
# Ilvaric (conlang) rendering.  Clause order = Subject Object Verb (SOV).
# NP order = [def-]Noun[-pl][-case]  Adjective[-pl]  Numeral
# ----------------------------------------------------------------------------
def _conlang_np(ent, role, lang):
    r = lang["roots"][("noun", ent["root"])]
    aff = lang["affix"]
    stem = r
    if ent["number"] == "pl":
        h = _harmony(stem)
        stem = _glue_suffix(stem, aff["plural"][h])
    if role == "object":
        h = _harmony(stem)
        stem = _glue_suffix(stem, aff["objcase"][h])
    if ent["definite"]:
        stem = _glue_prefix(aff["def_prefix"], stem)
    words = [stem]
    for a in ent["adjs"]:
        aroot = lang["roots"][("adj", a)]
        if ent["number"] == "pl":
            h = _harmony(aroot)
            aroot = _glue_suffix(aroot, aff["plural"][h])
        words.append(aroot)
    if ent["numeral"] is not None:
        words.append(lang["roots"][("num", ent["numeral"])])
    return " ".join(words)


def _conlang_vp(verb, subj_number, lang):
    aff = lang["affix"]
    stem = lang["roots"][("verb", verb["root"])]
    # inner suffix: plural-subject agreement
    if subj_number == "pl":
        stem = _glue_suffix(stem, aff["agr_pl"])
    # negation suffix (outer)
    if verb["neg"]:
        stem = _glue_suffix(stem, aff["neg_suf"])
    # tense prefix
    if verb["tense"] == "past":
        stem = _glue_prefix(aff["past_pre"], stem)
    elif verb["tense"] == "fut":
        stem = _glue_prefix(aff["fut_pre"], stem)
    # negation prefix (outermost)
    if verb["neg"]:
        stem = _glue_prefix(aff["neg_pre"], stem)
    return stem


def render_conlang(meaning, lang):
    subj = meaning["subject"]
    verb = meaning["verb"]
    obj = meaning["object"]
    parts = [_conlang_np(subj, "subject", lang)]
    if obj is not None:
        parts.append(_conlang_np(obj, "object", lang))
    parts.append(_conlang_vp(verb, subj["number"], lang))
    return " ".join(parts)


# ----------------------------------------------------------------------------
# Meaning sampling
# ----------------------------------------------------------------------------
def _sample_entity(rng, role):
    number = rng.choice(["sg", "pl"])
    numeral = None
    if number == "pl" and rng.random() < 0.35:
        numeral = rng.choice([2, 3, 4, 5])
    nadj = rng.choices([0, 1, 2], weights=[0.5, 0.35, 0.15])[0]
    adjs = []
    if nadj >= 1:
        adjs.append(rng.choice(ADJ_SIZE))
    if nadj >= 2:
        adjs.append(rng.choice(ADJ_COLOR))
    return {
        "root": rng.choice(NOUNS),
        "adjs": adjs,
        "number": number,
        "definite": rng.random() < 0.5,
        "numeral": numeral,
    }


def sample_meaning(rng):
    vroot = rng.choice(list(VERBS.keys()))
    transitive = VERBS[vroot][0]
    subj = _sample_entity(rng, "subject")
    obj = _sample_entity(rng, "object") if transitive else None
    verb = {
        "root": vroot,
        "tense": rng.choice(["pres", "past", "fut"]),
        "neg": rng.random() < 0.4,
    }
    return {"subject": subj, "object": obj, "verb": verb}


# ----------------------------------------------------------------------------
# Compositional held-out rule: a meaning goes to the TEST split iff it matches
# one of these feature *conjunctions*.  Each individual feature still appears
# freely in TRAIN — only the COMBINATION is withheld, so the task rewards true
# systematic generalisation rather than memorising surface patterns.
# ----------------------------------------------------------------------------
def comp_holdout(meaning):
    subj = meaning["subject"]
    obj = meaning["object"]
    verb = meaning["verb"]

    # (A) future tense AND negation together -> novel prefix ordering ne-wo-...
    if verb["tense"] == "fut" and verb["neg"]:
        return True
    # (B) negation together with a plural subject -> novel suffix stack ...-im-a
    if verb["neg"] and subj["number"] == "pl":
        return True
    # (C) two adjectives on a definite plural noun (subject or object)
    for ent in (subj, obj):
        if ent is not None and ent["definite"] and ent["number"] == "pl" \
                and len(ent["adjs"]) == 2:
            return True
    return False
