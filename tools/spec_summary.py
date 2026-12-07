"""Summarise a Plexus spec in three parts -- header, entities, operators -- as text or LaTeX.

    python tools/spec_summary.py config/tissue/sheet_morphogen_die.yaml
    python tools/spec_summary.py <spec> --format tex
    python tools/spec_summary.py <spec> --format tex --frame --movie Movies/sheet_die \
        --title "A sheet that dies where the morphogen is high" --out slides/

The three parts are the three questions a spec answers, in the order the paper asks them:

    HEADER      what is being run -- name, dimension, box, timestep, how long, what scale
    ENTITIES    what exists -- the sets, how many of each, what state each carries, and the
                containment and relations between them
    OPERATORS   what happens -- the activities in SCHEDULE order, each with its equation and
                the parameter values THIS spec gives it

Everything factual is read from the spec and from the live operator registry, so a summary
cannot drift from either. The equations come from one of three places, in this order, and the
source is always reported so a reader knows which they are looking at:

    1. `equation=` on the operator's own `@register_operator(...)`, stamped as `cls.EQUATION`
       exactly as `title=` is -- the operator carries its own maths;
    2. the hand-authored LaTeX in `tools/operator_equations.py:ENRICH`, the equation the operator
       library page shows, so the deck and the site cannot disagree;
    3. the indented display maths in the operator's own docstring, transliterated from ASCII;
    4. no equation -- the first sentence of the docstring stands in, and the slide says so.

`--frame` emits a whole beamer frame in the deck convention: the movie on the left, this
summary on the right, so a slide is one command and no prose is written by hand.
"""
from __future__ import annotations

import argparse
import contextlib
import html as htmlmod
import importlib.util
import os
import re
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import yaml                                     # noqa: E402

import plexus                                   # noqa: E402,F401
import plexus.operators                         # noqa: E402,F401  self-registers the library
import plexus.models.entities                   # noqa: E402,F401
from plexus import schema                       # noqa: E402
from plexus.models import registry as R         # noqa: E402


# --------------------------------------------------------------------------- #
#  The library's own equation table, imported rather than copied
# --------------------------------------------------------------------------- #
def _enrich() -> dict:
    """`ENRICH` from tools/operator_equations.py -- the hand-authored equations, one table for every pane and slide."""
    path = os.path.join(ROOT, "tools", "operator_equations.py")
    spec = importlib.util.spec_from_file_location("_plexus_operator_equations", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, "ENRICH", {})


ENRICH = _enrich()

# The elementary families of the algebra of activities (paper Figure 1), with the symbol each
# is written with there, so a slide names an operator's family the way the paper does.
KIND_SYMBOL = {
    "lateral":    r"\mathcal{O}_E",
    "aggregate":  r"\textstyle\sum_\pi",
    "broadcast":  r"\pi^{*}",
    "exchange":   "push/pull",
    "field":      r"\partial_t\phi",
    "rewire":     r"\mathcal{R}\!:\!E",
    "structural": r"|S|",
    "seed":       r"x_0",
}
# THE NINE KINDS: eight activities and the seed (paper Figure 1). `divide` and `die` are
# separate kinds in the registry and separate glyphs in the figure, which draws the bracket
# "structural" around the pair; an operator registered under that umbrella kind is listed
# beside them rather than silently folded into one or the other.
KIND_LABEL = {
    "lateral": "lateral", "aggregate": "aggregate", "broadcast": "broadcast",
    "exchange": "exchange", "field": "field", "rewire": "rewire", "divide": "divide",
    "die": "die", "structural": "structural", "seed": "seed",
}


def group_by_kind(ops: list[dict]) -> list[tuple[str, list[dict]]]:
    """Operators gathered under their kind, in the order the SCHEDULE reaches each kind.

    Not the order of Figure 1. A reader follows a run: the seed establishes the entities, a
    rewire then decides who neighbours whom, and only then does a lateral activity have a
    relation to act over. Sorting by the figure's order would print that backwards, which is why
    the grouping follows first appearance in the operator list -- seeds, then schedule order.
    """
    by = {}
    for o in ops:
        by.setdefault("seed" if o["phase"] == "seed" else (o["kind"] or "lateral"), []).append(o)
    return list(by.items())                      # dicts keep insertion order: first use wins


KIND_GLOSS = {
    "lateral":    "within-set interaction over a relation",
    "aggregate":  "children to parent, up the containment",
    "broadcast":  "parent to children, down the containment",
    "exchange":   "set and field exchange",
    "field":      "a field's own dynamics",
    "rewire":     "rebuild the relation each tick",
    "structural": "change the entities themselves",
    "seed":       "establish the initial condition",
}


# --------------------------------------------------------------------------- #
#  Docstring maths: find it, and turn the ASCII into LaTeX
# --------------------------------------------------------------------------- #
# An indented docstring line is DISPLAY MATHS when it states a relation (it has an `=`, a `<-`
# or a `~`) and carries at least one mathematical token. YAML lines (`key: value`) and prose
# are rejected first. This is deliberately looser than the site builder's _is_ascii_math, which only
# needs to DROP such lines from prose; here they are the thing being kept.
_YAMLISH = re.compile(r"^\s*[\w.]+:\s")
_MATH_TOKEN = re.compile(
    r"[Σ∑²³·×⊗≈→√∇∂]|\bsum_|\bexp\(|\bsqrt|\bgrad\b|\bd[a-z]+/d[a-z]+|"
    r"[*/^]|\b[A-Za-z]_[A-Za-z0-9{]|\|\S+\||\\[a-z]+")
# Prose gives itself away by its function words. A docstring line can hold an `=` and still be a
# sentence ("force = -grad E, overdamped, no active term -- and"), so a line carrying three or
# more of these is rejected however mathematical the rest of it looks.
_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "this", "that", "which", "and", "or", "not", "but",
    "with", "from", "its", "it", "of", "to", "in", "on", "by", "as", "be", "so", "no", "for",
    "at", "than", "then", "when", "what", "does", "do", "has", "have", "each", "every", "same",
    "other", "there", "they", "their", "one", "two", "into", "over", "under", "because",
}


def _is_prose(s: str) -> bool:
    """True when a fragment reads as a sentence: three or more function words of two letters up.

    Single letters are never counted, because `a` in `a = activator` is a variable, not an article.
    """
    return sum(w in _STOPWORDS for w in re.findall(r"[A-Za-z]{2,12}", s.lower())) >= 3


def _strip_annotation(s: str) -> str:
    """Drop the trailing annotation -- what follows a 3-space gutter once the equation is complete.

    A gutter only separates an annotation from the equation once the equation has actually been
    stated, so nothing is cut until a relation symbol has been seen: `A_f   = (1/2)|...|` is one
    equation whose gutter is alignment, while `da/dt = ...   a = activator, and its own
    autocatalyst` is an equation followed by a gloss. A kept tail must carry no function word at
    all, which is what separates `u = substrate` from a sentence about it.
    """
    parts = re.split(r"\s{3,}", s)
    kept, stated = [parts[0]], bool(re.search(r"=|<-|->", parts[0]))
    for p in parts[1:]:
        if not stated:                                   # still inside the equation
            kept.append(p)
            stated = bool(re.search(r"=|<-|->", p))
            continue
        words = re.findall(r"[A-Za-z]{2,12}", p.lower())
        if re.search(r"=|<-|->", p) and not any(w in _STOPWORDS for w in words) \
                and len(p.split()) <= 6:
            kept.append(p)
        else:
            break
    return "   ".join(kept).rstrip(" ,")


def docstring_math(doc: str, max_lines: int = 3) -> list[str]:
    """The indented display-maths lines of a docstring, in order, at most `max_lines` of them."""
    out = []
    for ln in (doc or "").split("\n"):
        indent = len(ln) - len(ln.lstrip())
        s = ln.strip()
        if indent < 4 or not s or _YAMLISH.match(ln):
            continue
        if ("=" not in s and "<-" not in s and "->" not in s) or not _MATH_TOKEN.search(s):
            continue
        s = _strip_annotation(s)                         # the prose tail goes before the test
        if _is_prose(s):                                 # a sentence, not an equation
            continue
        if s.endswith(".") and len(s.split()) > 6:
            continue
        out.append(s)
        if len(out) >= max_lines:
            break
    return out


# ASCII -> LaTeX, longest key first so `sum_` is not eaten by `s`. Only tokens that are
# unambiguous in this codebase's docstrings are listed; anything unlisted is passed through,
# which is why the result is always checked by eye in the compiled deck.
_TRANSLIT = [
    (r"\bsum_\{([^}]*)\}", r"\\sum_{\1}"), (r"\bsum_(\w+)", r"\\sum_{\1}"), (r"\bsum\b", r"\\sum"),
    (r"\bsqrt\(([^)]*)\)", r"\\sqrt{\1}"), (r"\bsqrt\b", r"\\sqrt"),
    (r"\bexp\(([^)]*)\)", r"e^{\1}"),
    (r"\bd([A-Za-z]\w*)/d([A-Za-z]\w*)", r"\\tfrac{d\1}{d\2}"),
    (r"\bgrad\b", r"\\nabla"), (r"\bLambda\b", r"\\Lambda"), (r"\blambda\b", r"\\lambda"),
    (r"\bDelta\b", r"\\Delta"), (r"\bdelta\b", r"\\delta"), (r"\bsigma\b", r"\\sigma"),
    (r"\bzeta\b", r"\\zeta"), (r"\btau\b", r"\\tau"), (r"\bomega\b", r"\\omega"),
    (r"\brho\b", r"\\rho"), (r"\beta\b", r"\\eta"), (r"\bmu\b", r"\\mu"), (r"\bnu\b", r"\\nu"),
    (r"\bchi\b", r"\\chi"), (r"\bphi\b", r"\\phi"), (r"\btheta\b", r"\\theta"),
    (r"\bpi\b", r"\\pi"), (r"\bepsilon\b", r"\\epsilon"), (r"\bkappa\b", r"\\kappa"),
    (r"\bdeg\(", r"\\deg("), (r"\brelu\b", r"\\mathrm{relu}"), (r"\bmin\b", r"\\min"),
    (r"\bmax\b", r"\\max"), (r"\bmean\b", r"\\mathrm{mean}"), (r"\bclamp\b", r"\\mathrm{clamp}"),
    (r"<->", r"\\leftrightarrow"), (r"->", r"\\to"), (r"<-", r"\\leftarrow"),
    (r"\s~\s", r" \\sim "), (r"\bhat\b", r"\\hat"),
]
_SUB = re.compile(r"(?<=[A-Za-z0-9])_([A-Za-z0-9]{2,})\b")      # v_eq -> v_{eq}


_WORD = re.compile(r"(?<![\\{])\b([A-Za-z]{3,})\b(?![}])")


def translit(s: str) -> str:
    """ASCII docstring maths to inline LaTeX. Conservative: unknown tokens pass through.

    A docstring writes its maths for a terminal, so it says `sum_f`, ` x ` for a cross product
    and spells whole words inside the formula. Left alone in maths mode those words set as a
    product of italic letters, so every alphabetic run of three letters or more that is not
    already a macro is wrapped upright in `\\mathrm`.
    """
    s = s.replace("\\", " ")
    prefix = re.match(r"^(.{0,80}?[a-z]{3,}[^:]*):\s+(?=\S)", s)   # a prose lead-in, then the maths
    if prefix and _is_prose(prefix.group(1)):
        s = s[prefix.end():]
    for pat, rep in _TRANSLIT:
        s = re.sub(pat, rep, s)
    s = re.sub(r"(?<= )in(?= )", r"\\in", s)
    s = re.sub(r"(?<= )x(?= )", r"\\times", s)
    s = _SUB.sub(r"_{\1}", s)
    s = re.sub(r"\^(\w+)", r"^{\1}", s)
    s = _WORD.sub(lambda m: r"\mathrm{%s}" % m.group(1), s)
    s = s.replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")
    s = re.sub(r"\s{2,}", r" \\quad ", s.strip()).rstrip(" .")
    return s


def equation_for(name: str, cls) -> tuple[str, str, list[str]]:
    """(LaTeX, provenance, the ASCII lines) for one operator.

    The ASCII lines are returned alongside so the text renderer prints exactly what the LaTeX was
    made from -- re-deriving them from the registry would read a different class whenever the
    spec selected an implementation variant, and the two outputs would disagree.
    """
    # A MODEL VARIANT IS A DIFFERENT HYPOTHESIS AND MUST NOT BORROW ONE. `getattr` found an
    # EQUATION through inheritance and `ENRICH` is keyed by operator NAME, so every variant of
    # `cell_chem_react` that declared no equation of its own was shown Gray-Scott's: the May-Leonard
    # slide printed da/dt and du/dt over a state that is u, v and w, and the coupled slide printed
    # one pair over four columns. The registry already carries the distinction that decides it --
    # an `implementation:` variant is the same biology computed differently and SHOULD share its
    # equation (squared_law[warp] is squared_law), a `model:` variant is not and must say its own.
    # Only the contract's default model, and implementation variants of anything, may fall back.
    own = vars(cls).get("EQUATION", "") if cls else ""
    axis = getattr(cls, "VARIANT_AXIS", "implementation") if cls else "implementation"
    variant = getattr(cls, "IMPLEMENTATION", "default") if cls else "default"
    try:
        default = R.get_contract(name).default
    except Exception:                                               # noqa: BLE001
        default = variant
    same_biology = axis != "model" or variant == default
    declared = own or ((getattr(cls, "EQUATION", "") if cls else "") if same_biology else "")
    enriched = (ENRICH.get(name) or {}).get("equation") if same_biology else None
    # A REWIRE'S RELATION IS CALLED `edges`, NOT `E`. Every rewire equation opens by naming the set
    # of pairs it builds -- `E = {(i, j) : ...}` -- and a single capital on a slide reads as an
    # energy, which is exactly what `E` means in the lateral written a few lines below it
    # (`cell_mechanics`: E = sum_f [...]). Only the LEADING symbol of a REWIRE's equation is
    # rewritten, so an `E` anywhere else, in any kind of operator, is left as it was written.
    if cls is not None and getattr(cls, "KIND", "") == "rewire":
        _lead = re.compile(r"^(\$\$\s*)E(?=\s*(?:\\[;,:!]\s*)*=)")
        declared = _lead.sub(r"\1\\mathrm{edges}", declared.strip()) if declared else declared
        enriched = _lead.sub(r"\1\\mathrm{edges}", enriched.strip()) if enriched else enriched
    lines = docstring_math(cls.__doc__ or "")
    if declared:                                    # the operator's own, and it outranks the rest
        return declared.strip(), "registered", lines
    if enriched:
        return enriched.strip(), "library", lines
    if lines:
        return "", "docstring", lines
    return "", "none", []


# --------------------------------------------------------------------------- #
#  Reading the spec
# --------------------------------------------------------------------------- #
def prettify(name: str) -> str:
    """`cell_chem_diffuse` -> `Cell chem diffuse`: the fallback when an operator has no title."""
    t = name.replace("_", " ").strip()
    return t[:1].upper() + t[1:]


def lower_first(text: str) -> str:
    """Lowercase the opening letter, unless the first word is a name or an acronym.

    Everything in the right-hand column is a LABEL, not a sentence, and a column of labels that
    each start with a capital reads as a list of headings. So `Build the cell mesh` is set as
    `build the cell mesh` -- while `T1 neighbour exchange`, `MPM` and `Gray-Scott` keep their
    capitals, which are part of the name rather than the start of a sentence.
    """
    if not text:
        return text
    head = text.split()[0]
    if head[1:] != head[1:].lower() or head.isupper():     # T1, MPM, Gray-Scott
        return text
    return text[0].lower() + text[1:]


def op_title(name: str, cls) -> str:
    """The name an operator is CALLED, declared at registration as `title=`.

    `register_operator(**tags)` stamps every tag as an upper-case class attribute, so a title
    needs no registry change -- only the word. An operator that has not been given one falls
    back to its identifier with the underscores taken out, which reads as a machine name and is
    meant to: `--audit` lists exactly those, so the gap is visible instead of silent.
    """
    t = (getattr(cls, "TITLE", "") or prettify(name)) if cls else prettify(name)
    # ONE RATE EQUATION PER SPECIES, SO TWO OR MORE SPECIES ARE REACTIONS. A title is written once,
    # at registration, in the singular -- "Autocatalytic reaction" -- and every reaction model in
    # the library carries two to four species, each with its own d/dt, so the singular was wrong on
    # every slide that showed one. The species count is declared on the class (`species=`), so the
    # number is read rather than guessed, and only the bare word "reaction" is touched: a title
    # already plural, or one that does not name a reaction, is left exactly as written.
    sp = vars(cls).get("SPECIES") if cls else None
    if sp and len(sp) > 1:
        t = re.sub(r"\b([Rr])eaction\b", r"\1eactions", t)
    return t


def first_sentence(doc: str) -> str:
    """The opening sentence of a docstring, however many lines it wraps over."""
    para = []
    for ln in (doc or "").strip().split("\n"):
        if not ln.strip():
            break
        para.append(ln.strip())
    text = re.sub(r"^[\w<>./()-]+\s*(--|—|:)\s*", "", " ".join(para))
    m = re.search(r"(?<![A-Z])(?<!\b[A-Za-z])\.(?=\s+[A-Z(`]|$)", text)
    if m:
        text = text[:m.end()]
    return (text[:1].upper() + text[1:]) if text else ""


def set_count(name: str, sets: dict, seen: tuple = ()) -> int | None:
    """How many entities a set holds, following `parent`/`per_parent` up the containment.

    A child set states its size per parent, so its own size is that number times the parent's --
    the containment is what makes the count, and reading `n:` alone under-reports a child set by
    the parent's multiplicity. Returns None when the count is not declared (a seed operator
    builds it), rather than guessing.
    """
    if name in seen:                                    # a cycle: refuse rather than recurse
        return None
    s = sets.get(name) or {}
    if "per_parent" in s and s.get("parent"):
        per = s["per_parent"]
        if isinstance(per, dict):                       # a count per PARENT TYPE: sum count_t x per_t when the counts are declared
            pt = (sets.get(s["parent"]) or {}).get("types") or {}
            if pt and all("count" in t for t in pt.values()) and all(k in per for k in pt):
                return sum(int(t["count"]) * int(per[k]) for k, t in pt.items())
            return None
        p = set_count(s["parent"], sets, seen + (name,))
        return None if p is None else p * int(per)
    if "n" in s:
        return int(s["n"])
    return None


# A growing tissue declares `n:` as a CAPACITY -- the buffer division and death are allowed to
# fill -- while the seed says how many entities actually exist at frame 0. Reporting the buffer
# alone puts "65,004 cells" beside a movie of a 2,000-cell vesicle, so both are read and the
# slide prints the seeded count first. Only the `cell` set is looked up this way, from the one
# parameter name that means it across the library; nothing else is guessed.
SEEDED_FROM = {"cell": ("n_cells",)}


def _face_set(raw: dict) -> str | None:
    """The set a half-edge table's `face` map names -- the faces of the mesh a `seed_mesh` builds -- or None."""
    sets = raw.get("sets") or {}
    for s in sets.values():
        maps = (s or {}).get("maps") if isinstance(s, dict) else None
        if isinstance(maps, dict) and maps.get("face") in sets:
            return maps["face"]
    return None


def seeded_counts(raw: dict) -> dict:
    """set name -> how many entities its seed operator establishes, where a seed says so.

    `n_cells` is the number of FACES of the mesh the seed builds. In a vertex-model tissue the faces are the `cell` set; in a
    body wrapped in a membrane mesh (exp02: one cell, 1,600 membrane faces) they are another set -- the one the half-edge
    table's `face` map names -- and writing the 1,600 against the single declared `cell` read "cell 1,600 of 1 declared"""
    out = {}
    face = _face_set(raw)
    for o in (raw.get("seed") or []) + (raw.get("operators") or []):
        if not isinstance(o, dict):
            continue
        for set_name, keys in SEEDED_FROM.items():
            for k in keys:
                target = face or set_name
                if k in o and target in (raw.get("sets") or {}):
                    out[target] = int(o[k])
    return out


def _rel_word(key: str, target: str) -> str:
    """A relation's extra map in words: `face: cell` on a half-edge is 'borders one cell'."""
    return f"borders one {target}" if key == "face" else f"{key}: one {target}"


def read_sets(raw: dict) -> list[dict]:
    """One row per set: its size, what it is, its containment, its relation, its state."""
    sets = raw.get("sets") or {}
    seeded = seeded_counts(raw)
    rows = []
    for name, s in sets.items():
        maps = s.get("maps") or {}
        state = s.get("state") or {}
        types = s.get("types") or {}
        rows.append(dict(
            name=name,
            # THE NAME A READER IS GIVEN, when the spec gives one (`title:` on the set); the code name stays beside it
            title=str(s.get("title") or ""),
            n=set_count(name, sets),
            seeded=seeded.get(name),
            entity=s.get("entity") or s.get("mesh") or "",
            parent=s.get("parent") or "",
            per_parent=s.get("per_parent"),
            # AN EDGE SET (`edge_set: true`, `pre:` -> `post:`, its edges in `edges_file`) is a relation too; its
            # size is its edge count, read from the file (a connectome's 5,013 synapses, a readout's 92 junctions)
            relation=((maps.get("srce"), maps.get("trgt")) if maps else
                      (s.get("pre"), s.get("post")) if s.get("edge_set") else None),
            # THE OTHER MAPS OF A RELATION, which say what it BELONGS to. A half-edge runs vertex ->
            # vertex AND borders one cell (`face: cell`); printing only the first made the table
            # show no link at all between the cells and the edges that bound them (user, 2026-09-25).
            also={k: v for k, v in maps.items() if k not in ("srce", "trgt")} if maps else {},
            state=[dict(name=k,
                        role=(v or {}).get("role", ""),
                        width=(v or {}).get("width"),
                        integration=(v or {}).get("integration", ""))
                   for k, v in state.items()],
            types=list(types),
            edges_file=s.get("edges_file") or "",
        ))
        if s.get("edge_set") and s.get("edges_file") and rows[-1]["n"] is None:
            rows[-1]["n"] = edge_count(s["edges_file"])
    return rows


def edge_count(edges_file: str) -> int | None:
    """The number of edges in a `<group>/<name>.npz` under graphs_data (its `edge_index` is [2, E]), or None."""
    try:
        import numpy as np
        from plexus.paths import graphs_data_path
        z = np.load(graphs_data_path(edges_file))
        return int(z["edge_index"].shape[1])
    except Exception:                                               # noqa: BLE001
        return None


# WHAT EACH STATE BLOCK IS, in the words a reader of the equations needs. A block's name is the
# spec's own and it is terse -- `pos`, `chem` -- and it is the one thing on the page that says what
# every entity CARRIES. Without it an equation about `a` and `u` sits under a table that says only
# `cell 4,000`, and nothing tells the reader those two letters are the cell's own state.
BLOCK_WORD = {"pos": "position", "vel": "velocity", "chem": "morphogen"}
# WHAT A SPEC-DECLARED BLOCK IS, for the blocks the specs declare again and again without a `title:`; a block's own
# `title:`/`describe:` in the spec, then the entity's `state_notes`, then the Block's `describe` all come first. `pos` and `vel` are one word each.
BLOCK_DESCRIBE = {"pos": "position", "vel": "velocity", "chem": "morphogen concentrations, one column per species", "cen": "the cell's centroid",
                  "area": "the cell's face area", "vol": "the cell's volume", "pol": "the cell's polarity axis",
                  "age": "frames since the cell was born or last divided", "size": "the cell's growth size",
                  "per": "the cell's perimeter", "act": "activity"}


def state_details(raw: dict, r: dict) -> list[dict]:
    """Every state block of this set with its words: [{name, width, word, describe}], [] for a relation. The schema is the
    engine's own resolution (`_resolve_schema`: the spec's `state:`, else the entity's, else position and velocity), the
    words come, in order, from the spec's `title:`/`describe:` on the block, the entity's `state_notes`, the Block's
    `describe`, and BLOCK_DESCRIBE."""
    if r.get("relation"):
        return []
    _raw_set = (raw.get("sets") or {}).get(r["name"]) or {}
    _st = _raw_set.get("state") or {}
    try:
        from plexus import engine as _E
        from plexus.models.registry import _ENTITY_REGISTRY
        _dim = int((raw.get("general") or {}).get("dim", raw.get("dim", 2)) or 2)
        _sp = any(isinstance(o, dict) and o.get("op") == "seed_positions" and o.get("at") == r["name"]
                  for o in list(raw.get("seed") or []) + list(raw.get("operators") or []))
        blocks = list(_E._resolve_schema(_raw_set, _dim, r["name"], spatial=_sp).blocks)
        ent = _ENTITY_REGISTRY.get(str(_raw_set.get("entity") or r["name"]))
        notes = dict(getattr(ent, "STATE_NOTES", None) or {}) if ent else {}
        # AN ENTITY OF DEPTH >= 1 (the `cell`) DESCRIBES ITSELF THROUGH ITS CHILDREN ("the centroid of its material points"). A set that merely
        # shares its name -- 4,800 free dots called `cell` -- has none, and the note would be false of it: its words are the plain ones.
        if ent and (getattr(ent, "DEPTH", 0) or 0) >= 1 and not any(isinstance(x, dict) and x.get("parent") == r["name"]
                                                                      for x in (raw.get("sets") or {}).values()):
            notes = {}
    except Exception:                                               # noqa: BLE001
        return [dict(name=v["name"], width=v.get("width"), word=BLOCK_WORD.get(v["name"], v["name"]), describe="")
                for v in r.get("state") or []]
    out = []
    for b in blocks:
        decl = _st.get(b.name) if isinstance(_st.get(b.name), dict) else {}
        word = str(decl.get("title") or "") or BLOCK_WORD.get(b.name, b.name)
        desc = (str(decl.get("describe") or decl.get("title") or "") or notes.get(b.name) or b.describe or BLOCK_DESCRIBE.get(b.name, ""))
        out.append(dict(name=b.name, width=int(b.width), word=word, describe=desc))
    # A FIRST-ORDER SET STILL HAS A VELOCITY. Declared with `pos` alone (`integration: first_order`, no rate block), the dots have no
    # stored `vel`, but the operator at the set emits one every step (`EMIT = "velocity"`: x += dt * v) -- the thing the whole law
    # computes. The pane listed `pos` alone, as if nothing moved the dots; it now adds `vel`.
    if blocks and not any(b.role == "rate" or b.integration == "rate" for b in blocks):
        pos = next((b for b in blocks if b.name == "pos"), None)
        for o in list(raw.get("operators") or []):
            if pos is None or not isinstance(o, dict) or o.get("at") != r["name"]:
                continue
            try:
                cls = R.get_operator(o["op"], o.get("implementation"), o.get("model"))
            except Exception:                                       # noqa: BLE001
                continue
            if getattr(cls, "EMIT", None) == "velocity":
                out.append(dict(name="vel", width=int(pos.width), word="velocity", describe=BLOCK_DESCRIBE["vel"]))
                break
    return out


def species_of(raw: dict, set_name: str) -> dict:
    """{column: symbol} for a set's `chem` block, from the operators acting on it.

    THE MODEL IS THE AUTHORITY, not the spec. A spec says only `chem: {width: 2}`; which column is
    the activator is a property of the reaction model, and each model now says so in its
    registration as `species=((symbol, meaning), ...)` -- stamped as `cls.SPECIES`, exactly as
    `title=` and `equation=` are. The span starts at the operator's `chan`, because that is how a
    model is placed in the block (`chan` is a COLUMN index: a second Gray-Scott pair sits at 2).
    The seed section is read too, so a spec whose chemistry is seeded and not yet reacting still
    names nothing it cannot back -- and an operator whose class declares no species names nothing.
    """
    cols = {}
    # THE REACTION NAMES THE COLUMNS; THE SEED ONLY FILLS WHAT NOTHING ELSE NAMED. Walked seed-first,
    # the two seeds of a coupled Gray-Scott each claimed their pair as `a, u`, and the reaction's
    # `a1, u1, a2, u2` -- the names its equation is written in -- lost every column. The dynamics
    # operators go first; a seed names a column only on a slide where nothing reacts yet, which is
    # exactly the slide where the seed is the only thing that knows.
    lines = ([o for o in (raw.get("operators") or [])] + [o for o in (raw.get("seed") or [])])
    for o in lines:
        if not isinstance(o, dict) or o.get("at") != set_name:
            continue
        try:
            cls = R.get_operator(o["op"], o.get("implementation"), o.get("model"))
        except Exception:                                           # noqa: BLE001
            continue
        # DECLARED ON THIS CLASS, NOT INHERITED. `species=` is stamped per registration, and a
        # variant that subclasses another without declaring its own would otherwise speak with its
        # parent's names: the simplex seed of the three-species model inherited the default seed's
        # `a, u` and labelled May-Leonard's columns as Gray-Scott's.
        sp = vars(cls).get("SPECIES")
        if not sp:
            continue
        c0 = int(o.get("chan", 0) or 0)
        for k, item in enumerate(sp):
            cols.setdefault(c0 + k, item[0] if isinstance(item, (tuple, list)) else str(item))
    return cols


def state_labels(raw: dict, r: dict, max_blocks: int = 6) -> list[str]:
    """What an element of this set carries: ['position', 'morphogen a, u'], or [] for a relation.

    A SET THAT DECLARES NO `state:` STILL HAS ONE. The engine gives it `spatial_schema(dim)`, a
    position and a velocity, and a boids or Vicsek spec relies on exactly that -- so reading only
    the spec's `state:` key reported those cells as carrying nothing, on the slides where the
    velocity is the thing aligning.
    """
    if r.get("relation"):
        return []
    # THE ENGINE'S OWN RESOLUTION, NOT A RE-DERIVATION OF IT. This guessed "the spec's `state:`,
    # else position and velocity", which is two of the engine's three rules: `_resolve_schema`
    # also consults the ENTITY's registered schema (a `neuron` carries voltage, not a velocity),
    # and a summary that skips that rule describes a state the run does not have. Asking the
    # resolver itself means the pane, the deck and the text can only ever say what Plexus builds.
    # It is also what made this worth checking at all: the demo cells declared their own `state:`
    # and so carried NO velocity, while the seed's title promised "positions, velocities".
    try:
        from plexus import engine as _E
        _raw_set = (raw.get("sets") or {}).get(r["name"]) or {}
        _dim = int((raw.get("general") or {}).get("dim", raw.get("dim", 2)) or 2)
        # THE SAME `spatial` FACT THE ENGINE USES: a set some `seed_positions` places.
        _sp = any(isinstance(o, dict) and o.get("op") == "seed_positions" and o.get("at") == r["name"]
                  for o in list(raw.get("seed") or []) + list(raw.get("operators") or []))
        _sch = _E._resolve_schema(_raw_set, _dim, r["name"], spatial=_sp)
        blocks = [b.name for b in _sch.blocks]
        widths = {b.name: b.width for b in _sch.blocks}
    except Exception:                                               # noqa: BLE001
        blocks = [v["name"] for v in r["state"]] or ["pos", "vel"]
        widths = {v["name"]: v.get("width") for v in r["state"]}
    _st = ((raw.get("sets") or {}).get(r["name"]) or {}).get("state") or {}
    out = []
    for b in blocks:
        # a block's own `title:` in the spec first -- `psi` is "membrane potential", `nK_in` "K+ inside the cell"
        word = str((_st.get(b) or {}).get("title") or "") or BLOCK_WORD.get(b, b)
        if b == "chem":
            cols = species_of(raw, r["name"])
            w = int(widths.get("chem") or 0)
            names = ([cols[i] for i in range(w) if i in cols] if w else [cols[i] for i in sorted(cols)])
            if names:
                word = "morphogen " + ", ".join(names)
        out.append(word)
    # WHAT THE MODEL IS ABOUT GOES FIRST. A vertex-model cell carries a dozen bookkeeping blocks --
    # area, centroid, A0, P0, V0f, alive, age -- and in declaration order they buried the morphogen
    # behind "+11 more", on a slide whose subject was the morphogen. The blocks with a meaning of
    # their own lead; the rest keep their order after them.
    lead = [w for b, w in zip(blocks, out) if b in BLOCK_WORD]
    rest = [w for b, w in zip(blocks, out) if b not in BLOCK_WORD]
    out = lead + rest
    if len(out) > max_blocks:
        out = out[:max_blocks] + [f"+{len(out) - max_blocks} more"]
    return out


def _grid_shape(raw: dict, f: dict) -> str:
    """A `grid` field's shape: `res` cells per world unit on every axis, axis 0 spanning the world's
    first width (`plexus.operators.field_ops.ScalarField`) -- e.g. 14 x 128 x 128 -- and its channels."""
    g = raw.get("general") or {}
    w = g.get("world", 1.0)
    w = w if isinstance(w, (list, tuple)) else [w] + [1.0] * (int(g.get("dim", 2)) - 1)
    R = int(f["res"])
    shp = [int(round(float(w[0]) * R))] + [R] * (len(w) - 1)
    c = int(f.get("components", 1))
    return " x ".join(str(n) for n in shp) + (f", {c} channels" if c > 1 else "")


def read_fields(raw: dict) -> list[dict]:
    out = []
    for name, f in (raw.get("fields") or {}).items():
        f = f or {}
        out.append(dict(name=name, title=str(f.get("title") or ""), frame=f.get("frame", ""),
                        n_grid=f.get("n_grid") or f.get("n") or (_grid_shape(raw, f) if "res" in f else ""),
                        params={k: v for k, v in f.items() if k not in ("frame", "n_grid", "title")}))
    return out


def schedule_order(raw: dict) -> list[tuple[str, float | None]]:
    """The schedule flattened to (operator name, substep dt) in the order it runs."""
    out = []
    for step in (raw.get("schedule") or []):
        if isinstance(step, dict) and "steps" in step:
            dt = step.get("substep_dt")
            out.extend((s, dt) for s in step["steps"])
        elif isinstance(step, str):
            out.append((step, None))
    return out


def read_operators(raw: dict) -> list[dict]:
    """One row per operator, in schedule order, seeds first, with its equation and parameters."""
    declared = {}
    for o in (raw.get("operators") or []):
        declared.setdefault(o.get("op"), []).append(o)
    rows = []

    def row(o: dict, phase: str, substep_dt=None) -> dict:
        name = o.get("op")
        # `variant=`, THE AXIS-AGNOSTIC LOOKUP. This passed `model` in the IMPLEMENTATION slot, the
        # registry refused the axis mismatch -- by design, "the word is the claim" -- and the
        # `except` below silently took the DEFAULT class instead. So every `model:` variant was
        # summarised as its contract's default: May-Leonard and the coupled pair were both titled
        # "Autocatalytic reaction" and shown Gray-Scott's equation over state they do not have.
        # The spec has already been validated, so the axis check has nothing left to protect here;
        # the fallback stays only for a name the registry does not know at all.
        try:
            cls = R.get_operator(name, variant=o.get("implementation") or o.get("model"))
        except Exception:
            cls = R._OPERATOR_REGISTRY.get(name)
        kind = getattr(cls, "KIND", "") if cls else ""
        eq, prov, math = equation_for(name, cls) if cls else ("", "none", [])
        roles = dict(getattr(cls, "PARAM_ROLES", {}) or {}) if cls else {}
        required = list(getattr(cls, "REQUIRES_PARAMS", []) or []) if cls else []
        params = [dict(name=k, value=v, role=roles.get(k, ""), required=k in required)
                  for k, v in o.items()
                  if k not in ("op", "at", "to", "from", "emit", "implementation", "model")]
        return dict(name=name, title=op_title(name, cls), kind=kind, phase=phase,
                    probe=bool(getattr(cls, "PROBE", False)) if cls else False,
                    at=o.get("at", ""),
                    to=o.get("to"), frm=o.get("from"), emit=o.get("emit"),
                    impl=o.get("implementation") or o.get("model"),
                    # WHICH AXIS the variant is on: a `model:` is different physics, an `implementation:`
                    # the same physics computed differently -- a reader is told the first, not the second.
                    axis=("model" if o.get("model") else "implementation" if o.get("implementation") else ""),
                    substep_dt=substep_dt, equation=eq, provenance=prov, math=math,
                    # AN IMPLEMENTATION'S DOCSTRING IS ABOUT ITS NUMERICS ("the scatter as one Warp kernel"),
                    # so the physics is read from the operator it implements.
                    gloss=first_sentence(((R._OPERATOR_REGISTRY.get(name) if o.get("implementation") and not o.get("model")
                                           else cls) or cls).__doc__ or "") if cls else "",
                    params=params)

    for o in (raw.get("seed") or []):
        rows.append(row(o, "seed"))
    # THE i-th OCCURRENCE OF A TOKEN IS THE i-th DECLARED INSTANCE, as the engine binds it
    # (engine.py `_run_token`). This popped EVERY instance on a token's first occurrence and then
    # invented a bare `{"op": name}` row for each later one: exp04's hole spec, 8 pair_potentials
    # each named once in the schedule, was listed as "pair potential x15" (8 real + 7 phantom).
    # An occurrence past the declared count re-runs instances already listed, so it adds no row;
    # a token never declared (a builtin) still gets its bare row.
    seen = {n: 0 for n in declared}
    for name, dt in schedule_order(raw):
        if name not in declared:
            rows.append(row({"op": name}, "schedule", dt))
            continue
        i = seen[name]
        seen[name] = i + 1
        if i < len(declared[name]):
            rows.append(row(declared[name][i], "schedule", dt))
    for name in list(declared):
        declared[name] = declared[name][seen.get(name, 0):]
        if not declared[name]:
            del declared[name]
    for name, os_ in declared.items():                  # declared but never scheduled
        for o in os_:
            rows.append(row(o, "unscheduled"))
    # THE PAGE READS IN THE ORDER A MODEL IS BUILT, NOT THE ORDER IT IS STEPPED: what exists (seed),
    # then who talks to whom (rewire), then what they do (everything else). The schedule's own
    # order is kept inside each group, and the schedule itself is untouched -- this is the page.
    rank = lambda r: 0 if r["phase"] == "seed" else (1 if r["kind"] == "rewire" else 2)   # noqa: E731
    return sorted(rows, key=rank)


def human_time(seconds: float) -> str:
    """A duration a reader can picture, with the seconds kept beside it."""
    for scale, unit in ((86400.0, "day"), (3600.0, "hour"), (60.0, "minute")):
        if seconds >= 2 * scale:
            return f"{seconds / scale:.3g} {unit}s ({fmt_num(seconds)} s)"
    if seconds < 1e-3:
        return f"{seconds * 1e3:.3g} ms"
    return f"{fmt_num(seconds)} s"


TRAINING_KEYS = {"model", "learnable", "task", "training"}


def is_training(raw: dict) -> bool:
    """A TRAINING spec: `plexus.trainer`'s three-part declaration (model + learnable + task + training),
    or the older run spec of `plexus.tasks.spec_trainer` (spec + task + learnable + training, `io:`).
    Neither has sets of its own."""
    if not isinstance(raw, dict):
        return False
    return TRAINING_KEYS <= set(raw) or ({"spec", "task", "learnable", "training"} <= set(raw))


def is_model_to_model(raw: dict) -> bool:
    """A MODEL-TO-MODEL training spec (plexus.trainer_recurrent): model A trained on the stored run of model B (`A`, `B`, `training`)."""
    return isinstance(raw, dict) and {"A", "B", "training"} <= set(raw)


def from_model_to_model(raw: dict) -> dict:
    """A model-to-model spec in the training form `read_training` reads (exp08's movies of a training, 2026-11-22): model A and its learnables, the task =
    B's stored run (the reference), B's targets (what is observed) and the loss terms (each on its target, with its unit and weight), the ladder of
    rollout lengths as the horizon curriculum and the updates in all."""
    A, B, tr = raw["A"], raw["B"], dict(raw.get("training") or {})
    runs = B.get("runs") or ([B["run"]] if B.get("run") else [])
    obs = {t["name"]: f"{t.get('of', '')} {t.get('block', '')}".strip() for t in B.get("target") or [] if "name" in t}
    loss = [dict(term=f"{lt['term']} of {lt.get('b', '')}" + (f" (unit {fmt_num(lt['unit'])})" if "unit" in lt else ""), weight=lt.get("weight", 1))
            for lt in tr.pop("loss", []) or []]
    if isinstance(tr.get("iters"), (list, tuple)):
        tr["iters"] = sum(int(x) for x in tr["iters"])
    if tr.get("horizon_steps"):
        tr["horizon"] = list(tr["horizon_steps"])
    learn = [dict(e, **({"with": "one value for the whole set"} if e.get("with") == "scalar" else {})) for e in A.get("learnable") or []]
    return {"name": raw.get("name", ""), "model": A["model"], "learnable": learn,
            "task": {"reference": {"recording": ", ".join(runs)}, "observe": obs, "loss": loss}, "training": tr}


def is_multiscale(raw: dict) -> bool:
    """A MULTISCALE training spec (plexus.trainer_multiscale): levels, the parameters each level owns (`own`), `training`."""
    return isinstance(raw, dict) and {"levels", "own", "training"} <= set(raw)


def from_multiscale(raw: dict) -> dict:
    """A multiscale spec in the training form `read_training` reads: the lower level's model and the parameters it owns, the task = the
    movie the loss reads and the converted run that seeds the rollouts, the loss terms, the horizon ladder and the updates in all."""
    lo, tr, d = raw["levels"]["lower"], dict(raw.get("training") or {}), raw.get("data") or {}
    learn = [dict(op=e["at"][0], param=e["at"][1], **{k: e[k] for k in ("lr", "bounds", "title") if k in e})
             for e in raw.get("own") or [] if e.get("level", "lower") == "lower"]
    loss = [dict(term=k + "".join(f", {p} {fmt_num(v)}" for p, v in (t or {}).items() if p != "weight"), weight=(t or {}).get("weight", 1))
            for k, t in (tr.pop("loss", {}) or {}).items()]
    if tr.get("stages"):
        tr["horizon"] = [int(h) for h, _ in tr["stages"]]
        tr["iters"] = sum(int(n) for _, n in tr.pop("stages"))
    ref = {"recording": (d.get("source") or {}).get("path", "")}
    if (d.get("look") or {}).get("run"):
        ref["rollouts seeded from"] = d["look"]["run"]
    if tr.get("starts"):
        ref["start frames"] = tr.pop("starts")
    keep = lo.get("keep")
    return {"name": raw.get("name", ""), "model": lo["model"], "learnable": learn,
            "task": {"reference": ref, "observe": {"kept": keep if isinstance(keep, str) else ", ".join(keep or [])}, "loss": loss}, "training": tr}


def training_form(raw: dict) -> dict:
    """Any training spec in the form `read_training` reads."""
    return from_model_to_model(raw) if is_model_to_model(raw) else from_multiscale(raw) if is_multiscale(raw) else raw


def _model_path(path: str, raw: dict) -> str:
    """The forward spec a training spec trains. A run folder keeps the exact model it trained as
    `model.yaml` beside `config.yaml` (`plexus.trainer.train` copies both), so that copy wins over
    the repo path, which may have moved on since."""
    beside = os.path.join(os.path.dirname(os.path.abspath(path)), "model.yaml")
    if os.path.basename(path) == "config.yaml" and os.path.exists(beside):
        return beside
    m = raw.get("model") or raw.get("spec") or (raw.get("A") or {}).get("model")      # a model-to-model spec: its model A
    return m if os.path.isabs(m) else os.path.join(ROOT, m)


def read_training(raw: dict, ops: list[dict], fields: dict | None = None) -> dict:
    """The THIRD part of a training declaration, beside entities and activities (plexus2.tex, "Training
    differentiable models"): what is learnable and in which representation, the task (reference,
    observable, drive, loss), and the scheme. Plain lines, read from the spec and nothing else."""
    title = {o["name"]: o["title"] for o in ops}

    def fmt(v):
        return ", ".join(fmt_num(x) for x in v) if isinstance(v, (list, tuple)) else fmt_num(v)
    learn = []
    for e in raw.get("learnable") or []:
        rep = e.get("with", "tensor")
        if "field" in e:
            what = f"the field {e['field']}"
            if rep == "hash":
                how = (f"Instant-NGP hash, {e.get('levels')} levels x {e.get('features')} features"
                       + (f", coarsest {fmt(e['base'])} cells" if "base" in e else "")
                       + (f", x{fmt_num(e['scale'])} per level" if "scale" in e else ""))
            else:
                how = "one free value per voxel"
        elif "param" in e:
            what = f"{e['param']} of {lower_first(title.get(e['op'], e['op']))} ({e['op']})"
            how = "tensor"
        else:
            what = f"the state {e['block']} of {e['of']}"
            how = (("lattice, K " + fmt_num(e["K"]) + " nodes per axis") if rep == "lattice" else
                   rep if rep == "one value for the whole set" else "one free value per element")
        extra = []
        if e.get("prior"):
            extra.append("prior " + ", ".join(f"{k} {fmt_num(v)}" for k, v in e["prior"].items()))
        if "bounds" in e:
            extra.append("bounds [" + ", ".join("-" if b is None else fmt_num(b) for b in e["bounds"]) + "]")
        if "lr" in e:
            extra.append(f"lr {fmt_num(e['lr'])}")
        # THE LINE A READER NEEDS IS WHAT THE LEARNABLE IS FOR: the entry's own `title:` when the training
        # spec gives one, else the operator's declared role for that parameter (`PARAM_ROLES`), else the
        # field's title -- read, never typed here.
        role = e.get("title")
        if not role and "param" in e:
            try:
                from plexus.models.registry import get_contract
                c = get_contract(e["op"])
                mdl = next((o.get("impl") for o in ops if o["name"] == e["op"]), None)
                cls = c.implementations.get(mdl) if mdl else None
                role = (getattr(cls, "PARAM_ROLES", {}) or {}).get(e["param"]) if cls else None
            except Exception:                                           # noqa: BLE001
                role = None
        if not role and "field" in e:
            role = next((f.get("title") for n, f in (fields or {}).items() if n == e["field"]), None)
        learn.append(dict(what=what, how=how, extra="; ".join(extra), role=role or what))
    t = raw.get("task") or {}
    if isinstance(t, str):                        # the older run spec: `task:` names a corpus, `io:` the lines
        io = raw.get("io") or {}
        t = {"reference": {"corpus": t}, "loss": "mse",
             "observe": {k[5:]: v for k, v in io.items() if k.startswith("read_")},
             "drive": {k[6:]: v for k, v in io.items() if k.startswith("drive_")}}
    ref = dict(t.get("reference") or {})
    kind = next((k for k in ("corpus", "shape", "recording", "field_recording", "trace_recording") if k in ref), "?")
    name = ref.pop(kind, "")
    ref_line = (f"{kind.replace('_', ' ')} {name}"
                + ("" if not ref else " (" + ", ".join(f"{k} {fmt(v)}" for k, v in ref.items()) + ")"))
    obs = t.get("observe") or {}
    drv = t.get("drive") or {}
    L = t.get("loss", "")
    terms = [{"term": L}] if isinstance(L, str) else list(L)
    loss = " + ".join((f"{fmt_num(x['weight'])} x " if x.get("weight", 1) != 1 else "") + x["term"]
                      + (f" [{x['reduction']}]" if x.get("reduction") else "") for x in terms if x.get("term"))
    tr = raw.get("training") or {}
    sch = [f"{tr.get('optimizer', 'adam')} lr {fmt_num(tr['lr'])}" if "lr" in tr else tr.get("optimizer", "adam")]
    if "lr_min_frac" in tr:
        sch[-1] += f" -> {fmt_num(100 * float(tr['lr_min_frac']))} % (cosine)"
    elif tr.get("schedule"):
        sch[-1] += f" ({tr['schedule']})"
    for k, lab in (("iters", "iterations"), ("epochs", "epochs"), ("batch", "batch")):
        if k in tr:
            sch.append(f"{lab} {fmt_num(tr[k])}" if k == "batch" else f"{fmt_num(tr[k])} {lab}")
    if tr.get("horizon"):
        sch.append("horizon curriculum " + fmt(tr["horizon"]))
    if tr.get("curriculum"):
        sch.append("horizon curriculum " + fmt(tr["curriculum"]) + " of the trial")
    if "n_trials" in tr:
        sch.append(f"{fmt_num(tr['n_trials'])} trials")
    if tr.get("stages"):
        sch.append(f"{len(tr['stages'])} stages")
    if "clip" in tr:
        sch.append(f"clip {fmt_num(tr['clip'])}")
    if tr.get("anneal"):
        sch.append(f"priors annealed at rate {fmt_num(tr['anneal'].get('rate'))} per {tr['anneal'].get('per', 'epoch')}")
    return dict(name=raw.get("name", ""), learnable=learn, reference=ref_line,
                observe=", ".join(f"{k} {fmt(v)}" for k, v in obs.items()),
                drive=", ".join(f"{k} {fmt(v)}" for k, v in drv.items()), loss=loss, scheme=", ".join(sch))


def summarise(path: str) -> dict:
    """The whole summary: header, entities, fields, operators -- and, for a TRAINING spec, the model it
    trains summarised the same way, with a third part, `training`."""
    raw = training_form(yaml.safe_load(open(path)) or {})
    if is_training(raw):
        mp = _model_path(path, raw)
        s = summarise(mp)
        s["training"] = read_training(raw, s["operators"], (yaml.safe_load(open(mp)) or {}).get("fields"))
        s["path"] = os.path.relpath(path, ROOT) if os.path.abspath(path).startswith(ROOT) else path
        return s
    with contextlib.redirect_stdout(sys.stderr):        # the loader's `[units]` note is not output
        sp = schema.load(path)                          # validates; raises on a malformed spec
    g = raw.get("general") or {}
    units = g.get("units") or {}
    n_rec = min(sp.n_frames, sp.record_cap)
    sets = read_sets(raw)
    for _r in sets:
        _r["state_labels"] = state_labels(raw, _r)
        _r["states"] = state_details(raw, _r)
    total = sum(r["n"] for r in sets if r["n"] and not r["relation"])
    um = float(units["length_um"]) if units.get("length_um") else None
    return dict(
        path=os.path.relpath(path, ROOT),
        header=dict(
            name=sp.name, title=sp.title, dim=sp.dim, world=sp.world_size, dt=sp.dt,
            n_frames=sp.n_frames,
            recorded=n_rec, boundary=sp.boundary, seed=sp.seed, engine=sp.engine,
            units=units,
            # A FRAME DURATION THAT CHANGES (`general.dt_schedule`) is summed, not multiplied out.
            seconds=((sum(f * d for f, d in sp.dt_schedule) if getattr(sp, "dt_schedule", None)
                      else sp.n_frames * sp.dt) * float(units.get("time_s", 1.0))) if units else None,
            dt_schedule=getattr(sp, "dt_schedule", None),
            um_per_unit=um,
            box_um=[w * um for w in sp.world_size] if um else None,
            n_entities=total,
        ),
        sets=sets, fields=read_fields(raw), operators=read_operators(raw),
        plotting=raw.get("plotting") or {},
    )


# --------------------------------------------------------------------------- #
#  Rendering: text
# --------------------------------------------------------------------------- #
def fmt_num(v) -> str:
    if isinstance(v, float):
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
            return f"{v:.3g}"
        return f"{v:g}"
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(fmt_num(x) for x in v) + "]"
    return str(v)


def render_text(s: dict, max_ops: int | None = None) -> str:
    h, out = s["header"], []
    out.append(h["name"])
    out.append("=" * len(h["name"]))
    box = " x ".join(fmt_num(w) for w in h["world"])
    line = (f"{h['dim']}D, box {box}, dt {fmt_num(h['dt'])}, {h['n_frames']:,} frames "
            f"({h['recorded']:,} recorded), {h['boundary']} boundary, seed {h['seed']}")
    out.append(line)
    if h["seconds"] is not None:
        scale = human_time(h["seconds"]) + " of physical time"
        if h["box_um"]:
            scale += ", box " + " x ".join(fmt_num(w) for w in h["box_um"]) + " um"
        out.append(scale)
    else:
        out.append("no units declared -- the run is dimensionless")
    out.append(f"{h['n_entities']:,} entities in {len([r for r in s['sets'] if not r['relation']])} sets, "
               f"{len(s['operators'])} operators")
    out.append(f"spec: {s['path']}")

    out.append("\nENTITIES AND CONTAINMENT")
    for r in s["sets"]:
        if r["relation"]:
            out.append(f"  {r['name']:<18} relation  {r['relation'][0]} -> {r['relation'][1]}"
                       + "".join(f", {_rel_word(k, v)}" for k, v in (r.get("also") or {}).items())
                       + (f", {fmt_num(r['n'])} of them" if r["n"] else ""))
            continue
        n = fmt_num(r["n"]) if r["n"] is not None else "seeded"
        if r.get("seeded") and r["n"] and r["seeded"] != r["n"]:
            n = fmt_num(r["seeded"])
        head = f"  {r['name']:<18} {n:>10}"
        if r.get("seeded") and r["n"] and r["seeded"] != r["n"]:
            head += f"  of {fmt_num(r['n'])} declared"
        if r["entity"]:
            head += f"  {r['entity']}"
        if r["parent"]:
            head += f"  [{fmt_num(r['per_parent'])} per {r['parent']}]"
        if r.get("title"):
            head += f"  -- {r['title']}"
        out.append(head)
        if r.get("state_labels"):
            out.append("      state: " + ", ".join(r["state_labels"]))
        if r["types"]:
            out.append("      types: " + ", ".join(r["types"]))
    for f in s["fields"]:
        out.append(f"  {f['name']:<18} {'field':>10}  frame {f['frame']}, grid {f['n_grid']}")

    out.append("\nOPERATORS AND EQUATIONS")
    ops = s["operators"][:max_ops] if max_ops else s["operators"]
    for o in ops:
        tag = {"seed": "seed", "unscheduled": "declared, not scheduled"}.get(o["phase"], o["kind"])
        head = f"  {o['name']:<22} {tag:<12} at {o['at']}"
        if o["to"]:
            head += f" -> {o['to']}"
        if o["frm"]:
            head += f" <- {o['frm']}"
        if o["emit"]:
            head += f", emits {o['emit']}"
        if o["impl"]:
            head += f" [{o['impl']}]"
        out.append(head)
        if o["math"]:
            for ln in o["math"]:
                out.append(f"      {ln}")
        elif o["gloss"]:
            out.append(f"      {o['gloss']}")
        if o["params"]:
            out.append("      " + ", ".join(
                f"{p['name']}={fmt_num(p['value'])}" + (f" ({p['role']})" if p["role"] else "")
                for p in o["params"]))
    if max_ops and len(s["operators"]) > max_ops:
        out.append(f"  ... and {len(s['operators']) - max_ops} more")
    t = s.get("training")
    if t:
        out.append(f"\nTRAINING  {t['name']}")
        for e in t["learnable"]:
            out.append(f"  learnable  {e['role']}   [{e['what']} -- {e['how']}" + (f"; {e['extra']}" if e["extra"] else "") + "]")
        for lab, key in (("reference", "reference"), ("observe", "observe"), ("drive", "drive"),
                         ("loss", "loss"), ("scheme", "scheme")):
            if t.get(key):
                out.append(f"  {lab:<10} {t[key]}")
    return "\n".join(out)


# --------------------------------------------------------------------------- #
#  Rendering: LaTeX
# --------------------------------------------------------------------------- #
def tex_escape(s: str) -> str:
    return (str(s).replace("\\", r"\textbackslash{}").replace("_", r"\_")
            .replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")
            .replace("$", r"\$").replace("^", r"\^{}"))


def containment(sets: list[dict], fields: list[dict]) -> list[dict]:
    """The sets as a TREE, because containment is the thing a flat table loses.

    A child set declares `parent:` and `per_parent:`, so it is printed one level in under its
    parent, carrying the multiplicity that makes its own count: 5,000,000 material points *per*
    the one cell is a different claim from two sets that happen to have those sizes. A relation
    set is printed at the level of the set it maps, as an edge between entities rather than as a
    population of its own. Fields close the list: they are not entities and are not counted as any.
    """
    by_name = {r["name"]: r for r in sets}
    kids = {}
    for r in sets:
        if r["parent"] and r["parent"] in by_name:
            kids.setdefault(r["parent"], []).append(r)
    rows = []

    def walk(r: dict, depth: int) -> None:
        kids_of = kids.get(r["name"], [])
        # A SET THAT EXISTS ONLY TO HOLD ONE CHILD IS NOT WORTH A ROW. A material block is
        # declared as a body of n=1 carrying the material points that are its substance, so the
        # pair is printed as the child alone, named for the parent it belongs to.
        if r["n"] == 1 and len(kids_of) == 1 and not r["relation"]:
            kid = dict(kids_of[0])
            kid["name"] = f"{r['name']}"
            kid["per_parent"] = None
            kid["parent"] = ""
            # A block's single material type is usually named after the block itself, and
            # printing "c_posts_a  73,759  c_posts_a" says the name twice and the fact once.
            kept = [t for t in (r["types"] or kid["types"]) if t != r["name"]]
            kid["types"] = kept
            rows.append(dict(kind="set", depth=depth, row=kid))
            return
        rows.append(dict(kind="set", depth=depth, row=r))
        for rel in sets:                                  # a relation sits under what it maps
            if rel["relation"] and rel["relation"][0] == r["name"] and rel is not r:
                rows.append(dict(kind="relation", depth=depth + 1, row=rel))
        for k in kids.get(r["name"], []):
            if k["relation"]:                             # an edge set with a `parent:` is still a relation: it
                continue                                  # sits under what it maps, never as a child body
            walk(k, depth + 1)

    for r in sets:
        if r["relation"] or (r["parent"] and r["parent"] in by_name):
            continue
        walk(r, 0)
    for f in fields:
        rows.append(dict(kind="field", depth=0, row=f))
    return rows


def render_entities_html(s: dict, href=None, extra=None) -> str:
    """The ENTITIES table of the watcher's `plexus` pane: what exists, as a containment tree.

    The rest of the pane -- the story and the GNN steps -- is `tools/spec_story.py`, which replaced
    the kind-grouped activity list that used to follow this table (2026-10-11): grouped by the
    paper's operator kinds (`lateral x6`, `structural x10`) and named by registry titles, it was
    correct and could not be read by anyone who was not the developer.
    """
    def esc(x):
        return htmlmod.escape(str(x))

    def named(r):
        """The plain-English title, the code name small beside it; the code alone when there is no title.
        With `href(row)` giving a URL (the entity class's source), the name is a link to it."""
        u = href(r) if href else None
        t = esc(r["title"] or r["name"]) if r.get("title") else esc(r["name"])
        if u:
            t = f'<a class="ps-ln" href="{esc(u)}" target="_blank" title="source on GitHub">{t}</a>'
        if r.get("title"):
            return f'{t} <span class="ps-g" style="font-size:85%">{esc(r["name"])}</span>'
        return t

    L = []
    L.append('<div class="ps-h">states</div>')                 # the heading reads "states" (Cedric, 2026-11-14: "change entities to states"; his talk's word for the sets and their state)
    L.append('<table class="ps-e">')
    for e in containment(s["sets"], s["fields"]):
        r, pad = e["row"], f'padding-left:{10 * e["depth"]}px'
        if e["kind"] == "relation":
            u = href(r) if href else None
            nm = (f'<a class="ps-ln" href="{esc(u)}" target="_blank" title="its declaration in the spec">{esc(r["name"])}</a>'
                  if u else esc(r["name"]))
            L.append(f'<tr><td style="{pad}" class="ps-rel">{nm}</td>'
                     f'<td class="ps-n">{fmt_num(r["n"]) if r["n"] else ""}</td>'
                     f'<td class="ps-g">{esc(r["relation"][0])} &rarr; {esc(r["relation"][1])}'
                     + "".join(f', {esc(_rel_word(k, v))}' for k, v in (r.get("also") or {}).items())
                     + (extra(r) if extra else "")
                     + '</td></tr>')
        elif e["kind"] == "field":
            L.append(f'<tr><td class="ps-en">{named(r)}</td><td class="ps-n"></td>'
                     f'<td class="ps-g">field, grid {esc(r["n_grid"])}</td></tr>')
        else:
            n = fmt_num(r["n"]) if r["n"] is not None else "seeded"
            note = []
            if r.get("seeded") and r["n"] and r["seeded"] != r["n"]:
                n = fmt_num(r["seeded"])
                note.append(f"of {fmt_num(r['n'])} declared")
            if r["parent"]:
                note.append(f"{fmt_num(r['per_parent'])} per {r['parent']}")
            # HOW MANY KINDS, NOT THREE OF THEIR NAMES. The list was truncated at three, so a set
            # of sixteen types read `cell 4,000 t00, t01, t02` -- which states a fact that is false
            # by omission, and is least informative exactly where it matters most, on the slide
            # whose subject is that there are sixteen. The count is always right and always short;
            # the names are in the `spec` tab beside this one.
            #
            # A SINGLE TYPE STILL SHOWS ITS NAME, because there the name IS the information and a
            # row reading `1 type` says less than nothing. And a lone type named after its own set
            # -- `types: {cell: {fraction: 1.0}}`, which is how a spec asks for one colour -- is
            # dropped entirely: `cell 4,000 cell` puts a word in the annotation column that carries
            # no fact at all.
            _ts = list(r["types"] or [])
            if len(_ts) > 1:
                note.append(f"{len(_ts)} types")
            elif _ts and _ts[0] != r["name"]:
                note.append(_ts[0])
            lead = ""
            # THE STATES IN PARENTHESES AFTER THE ENTITY, a click on the row opens what each one is (Cedric, 2026-11-04);
            # this replaced the `state: position, velocity` line that sat under every entity
            sts = r.get("states") or []
            paren = (f' <span class="ps-g" style="font-size:85%">({esc(", ".join(x["name"] for x in sts))})</span>' if sts else "")
            if sts:
                rows = "".join(f'<div><span class="ps-exh">{esc(x["name"])}</span>'
                               + (f' <span class="ps-g">[{x["width"]}]</span>' if (x["width"] or 0) > 1 else "")
                               + (f' &mdash; {esc(x["describe"])}' if x["describe"] else "") + '</div>' for x in sts)
                L.append(f'<tr class="ps-mrow" style="cursor:pointer" title="click: what the states are" '
                         f'onclick="var n=this.nextElementSibling;n.style.display=n.style.display===\'none\'?\'\':\'none\'">'
                         f'<td style="{pad}" class="ps-en">{lead}{named(r)}{paren}</td>'
                         f'<td class="ps-n">{n}</td><td class="ps-g">{esc("; ".join(note))}</td></tr>'
                         f'<tr style="display:none"><td colspan="3"><div class="ps-ex" style="margin-left:{10 * e["depth"] + 12}px">{rows}</div></td></tr>')
            else:
                L.append(f'<tr><td style="{pad}" class="ps-en">{lead}{named(r)}</td>'
                         f'<td class="ps-n">{n}</td><td class="ps-g">{esc("; ".join(note))}</td></tr>')
    L.append("</table>")

    return "\n".join(L)


def render_tex(s: dict, max_ops: int | None = None, show_params: bool = False,
               eq_for: int = 0, probes: bool = False) -> str:
    """`eq_for` is how many activities get their equation printed beneath them; 0 prints none."""
    """The summary as a beamer column body: the entities, then the activities.

    The two words are the paper's (plexus2.tex Sec. 2, and the site's front page): a model
    names the ENTITIES -- with their states, fields, relations and the hierarchy organizing
    them -- and the ACTIVITIES that transform them. The slide uses the same two nouns so a
    listener who has read either one is not learning a second vocabulary here.

    No header: the frame title already says which run this is, and repeating its box, timestep
    and frame count above every slide spends the column's height on what nobody reads. What is
    left is the hypothesis itself -- the entities with their containment, and the activities by
    the name each was registered under.
    """
    L = []
    L.append(r"\vspace{6pt}")          # a blank line under the title band, before the first word
    L.append(r"{\normalsize\textbf{states}}\\[4pt]")
    L.append(r"{\scriptsize\begin{tabular}{@{}lr@{\hspace{7pt}}l@{}}")
    for e in containment(s["sets"], s["fields"]):
        r, pad = e["row"], r"\hspace*{%dpt}" % (7 * e["depth"])
        if e["kind"] == "relation":
            L.append(rf"{pad}$\hookrightarrow$ {tex_escape(r['name'])} & {fmt_num(r['n']) if r['n'] else ''} & "
                     rf"\textcolor{{gray}}{{{tex_escape(r['relation'][0])} $\to$ "
                     rf"{tex_escape(r['relation'][1])}"
                     + "".join(f", {tex_escape(_rel_word(k, v))}" for k, v in (r.get("also") or {}).items())
                     + r"} \\")
        elif e["kind"] == "field":
            L.append(rf"{tex_escape(r['name'])} & & \textcolor{{gray}}{{field, "
                     rf"grid {tex_escape(r['n_grid'])}}} \\")
        else:
            n = fmt_num(r["n"]) if r["n"] is not None else "seeded"
            note = []
            if r.get("seeded") and r["n"] and r["seeded"] != r["n"]:
                n = fmt_num(r["seeded"])
                note.append(f"of {fmt_num(r['n'])} declared")
            if r["parent"]:
                note.append(f"{fmt_num(r['per_parent'])} per {tex_escape(r['parent'])}")
            if r["types"]:
                note.append(", ".join(tex_escape(t) for t in r["types"][:3]))
            lead = (rf"{pad}$\hookrightarrow$ " if e["depth"] else "")
            L.append(rf"{lead}{tex_escape(r['name'])} & {n} & "
                     rf"\textcolor{{gray}}{{{'; '.join(note)}}} \\")
            if r.get("state_labels"):
                L.append(rf"\multicolumn{{3}}{{@{{}}l}}{{{pad}\hspace*{{8pt}}\textcolor{{gray}}{{state: "
                         rf"{tex_escape(', '.join(r['state_labels']))}}}}} \\")
    L.append(r"\end{tabular}\par}")

    L.append(r"\vspace{10pt}{\normalsize\textbf{activities}}\\[4pt]")
    # A PROBE IS NOT AN ACTIVITY. `record the mesh each frame` and `how much matrix lies inside
    # the surface` change no state: they are measurements written as operators so they can be
    # scheduled, and listing them beside the mechanism invites a reader to count them as part of
    # it. They are declared `probe=True` at registration and dropped here unless asked for.
    ops = [o for o in s["operators"] if probes or not o["probe"]]
    ops = ops[:max_ops] if max_ops else ops
    L.append(r"{\scriptsize\begin{tabular}{@{}c@{\hspace{5pt}}l@{}}")
    shown, times, shown_eq = set(), {}, [0]
    for o in ops:
        times[o["title"]] = times.get(o["title"], 0) + 1
    for kind, group in group_by_kind(ops):
        if all(o["title"] in shown for o in group):      # every activity of this kind already listed
            continue
        L.append(rf"\raisebox{{-4pt}}{{\includegraphics[height=15pt]{{icons/{kind}.png}}}} & "
                 rf"\textcolor{{gray}}{{{KIND_LABEL.get(kind, kind)} $\times${len(group)}}} \\")
        # ONE ROW PER DISTINCT ACTIVITY, and never twice -- an MPM spec declares `mpm_scatter`
        # once per material, so the same activity would otherwise be listed eleven times. How
        # many of them there are is still worth saying, so the row carries a greyed count.
        for o in group:
            if o["title"] in shown:
                continue
            shown.add(o["title"])
            k = times[o["title"]]
            n = rf"\,\textcolor{{gray}}{{$\times${k}}}" if k > 1 else ""
            L.append(rf" & {tex_escape(lower_first(o['title']))}{n} \\[1pt]")
            # THE EQUATION UNDER ITS ACTIVITY, for as many as `eq_for` allows. It is set inline
            # with \displaystyle rather than as $$...$$, because the list is a tabular and an
            # `l` cell cannot hold display maths; the look is the same, the box is legal.
            if shown_eq[0] < eq_for and o["equation"]:
                body = o["equation"].strip()
                if body.startswith("$$") and body.endswith("$$"):
                    body = body[2:-2].strip()
                L.append(rf" & {{\tiny$\displaystyle {body}$}} \\[3pt]")
                shown_eq[0] += 1
    if max_ops and len(ops) == max_ops:
        L.append(r" & \textcolor{gray}{\ldots and more} \\")
    L.append(r"\end{tabular}\par}")
    return "\n".join(L)


FRAME = r"""\begin{frame}[t]{%(title)s}
\vspace*{\bandgap}
\begin{columns}[T,onlytextwidth]
\begin{column}{%(left)s\textwidth}
%(media)s
\end{column}
\begin{column}{%(right)s\textwidth}
%(body)s
\end{column}
\end{columns}
\end{frame}
"""


def render_frame(s: dict, title: str, movie: str | None, figure: str | None,
                 caption: str = "", left: float = 0.58, **kw) -> str:
    """A whole slide: media on the left, the spec summary on the right."""
    if movie:
        media = "\\playmovie{%s}" % movie
    elif figure:
        media = "\\panel{%s}" % figure
    else:
        media = "~"
    return FRAME % dict(title=title or tex_escape(s["header"]["name"]), left=f"{left:g}",
                        right=f"{1 - left - 0.02:g}", media=media,
                        body="\\fitcol{%%\n%s}" % render_tex(s, **kw))


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("spec", help="path to a Plexus spec YAML")
    ap.add_argument("--format", choices=["text", "tex", "both"], default="text")
    ap.add_argument("--out", help="write to this directory instead of stdout")
    ap.add_argument("--max-ops", type=int, default=None, help="list at most this many operators")
    ap.add_argument("--equations", type=int, default=2, help="typeset this many equations (tex)")
    ap.add_argument("--no-params", action="store_true", help="omit the parameter values")
    ap.add_argument("--probes", action="store_true",
                    help="list the measurement operators too (dropped by default)")
    ap.add_argument("--frame", action="store_true", help="wrap the tex in a whole beamer frame")
    ap.add_argument("--movie", help="movie basename for the left column (with --frame)")
    ap.add_argument("--figure", help="figure path for the left column (with --frame)")
    ap.add_argument("--caption", default="", help="caption under the media")
    ap.add_argument("--title", default="", help="frame title")
    ap.add_argument("--left", type=float, default=0.50, help="width of the media column")
    a = ap.parse_args()

    s = summarise(a.spec)
    pieces = {}
    if a.format in ("text", "both"):
        pieces["txt"] = render_text(s, max_ops=a.max_ops)
    if a.format in ("tex", "both"):
        kw = dict(max_ops=a.max_ops, show_params=not a.no_params, eq_for=a.equations,
                  probes=a.probes)
        pieces["tex"] = (render_frame(s, a.title, a.movie, a.figure, a.caption, a.left, **kw)
                         if a.frame else render_tex(s, **kw))
    if not a.out:
        print("\n\n".join(pieces[k] for k in ("txt", "tex") if k in pieces))
        return
    os.makedirs(a.out, exist_ok=True)
    for ext, body in pieces.items():
        dest = os.path.join(a.out, f"{s['header']['name']}.{ext}")
        with open(dest, "w") as f:
            f.write(body + "\n")
        print(dest)


if __name__ == "__main__":
    main()
