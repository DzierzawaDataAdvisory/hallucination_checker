"""Deterministic bibliographic comparison: does a search hit *unambiguously*
describe the reference we are verifying?

Every function here is pure — no LLM, no I/O, no import from `graph`. That is
deliberate: these decide when an LLM call can be skipped, so they must be
cheap, reproducible and testable without mocks. Callers pass plain strings and
dicts rather than `Reference` models, which keeps `services/` free of a
dependency on the graph layer.

Sizing of the thresholds is empirical. Replayed against 126 real references
from `eval_out/` (2026-08-03), `pick_unambiguous` at threshold 0.92 / margin
0.05 settled **67 of 113** candidate picks and chose a *different* work than
the LLM in **zero** of them. Raising the threshold to 0.95 or 0.98 only reduced
coverage without avoiding any disagreement — there were none to avoid.

`dedupe_candidates` is not cosmetic: running the same replay without it drops
coverage to 55. Twelve references were decidable but had a duplicate hit tying
the margin, so the gate abstained and the LLM was asked to choose between two
records of the identical work.
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Optional


def normalize_title(s: str) -> str:
    """Comparison form: diacritics stripped, casefolded, punctuation dropped.

    `Müller über "Datenqualität"!` → `muller uber datenqualitat`
    """
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.casefold()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return " ".join(s.split())


def title_ratio(a: str, b: str) -> float:
    """Similarity of two titles after normalization, in [0.0, 1.0].

    Returns 0.0 when either side normalizes to nothing: difflib rates '' against
    '' as a *perfect* match, which would let a reference without a title adopt
    an untitled candidate.
    """
    na, nb = normalize_title(a), normalize_title(b)
    if not na or not nb:
        return 0.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


def dedupe_candidates(candidates: list[dict]) -> list[dict]:
    """Collapse candidates describing the same work, keeping the first.

    Keyed on the DOI when present, else the normalized title. Duplicates are
    routine — CrossRef alone returns the same work more than once, and OpenAlex
    and CrossRef overlap heavily — and each duplicate would otherwise destroy
    `pick_unambiguous`'s margin, forcing an LLM call to choose between two
    identical records.

    Candidates with neither DOI nor title are kept unconditionally: there is
    nothing to compare them on, and dropping them would silently lose hits.
    """
    seen: set[str] = set()
    out: list[dict] = []
    for cand in candidates:
        doi = str(cand.get("doi") or "").strip().casefold()
        key = doi or normalize_title(str(cand.get("title") or ""))
        if not key:
            out.append(cand)
            continue
        if key in seen:
            continue
        seen.add(key)
        out.append(cand)
    return out


# A lone letter, optionally dotted — "A." / "J". Used to tell a dropped-comma
# name ("Aggarwal A.") from the ordinary given-name-first form ("Anna Müller").
_INITIAL_TOKEN = re.compile(r"^[^\W\d_]\.?$", re.UNICODE)


def surname(name: str) -> str:
    """`Müller, Anna` → `Müller`; `Anna Müller` → `Müller`; `vom Brocke, Jan` →
    `vom Brocke`; `Aggarwal A.` → `Aggarwal`.

    The last form matters because the extractor occasionally drops the comma. A
    trailing initial is the giveaway: it means the name is written surname-first
    after all, so the *leading* tokens carry the surname.
    """
    name = (name or "").strip()
    if not name:
        return ""
    if "," in name:
        return name.split(",", 1)[0].strip()
    parts = name.split()
    if len(parts) > 1 and _INITIAL_TOKEN.match(parts[-1]):
        return " ".join(parts[:-1])
    return parts[-1] if parts else ""


def _given_part(name: str) -> str:
    """Everything of a name that is not the surname. `''` when there is none."""
    name = (name or "").strip()
    if not name:
        return ""
    if "," in name:
        return name.split(",", 1)[1]
    parts = name.split()
    if len(parts) < 2:
        return ""
    return parts[-1] if _INITIAL_TOKEN.match(parts[-1]) else " ".join(parts[:-1])


def initial(name: str) -> str:
    """First letter of the given name, normalized and lowercased; `''` when the
    name carries no given part at all (`Müller` → `''`)."""
    return normalize_title(_given_part(name))[:1]


def given_initials(name: str) -> set[str]:
    """Every initial of the given-name part: `Kahn, Michael G` → `{'m', 'g'}`.

    Middle initials matter because citing `Kahn, G.` for `Michael G Kahn` is
    ordinary practice, not a different person — comparing only the first
    initial flagged correct citations.

    Returns `{''}` when the name has no given part, which reads as "nothing to
    contradict" at the call site.
    """
    given = normalize_title(_given_part(name))
    if not given:
        return {""}
    return {token[0] for token in given.split() if token}


def authors_match(
    ref_authors: list[str], meta_authors: list[str]
) -> tuple[bool, list[str]]:
    """Is every cited author present in the record? Returns (ok, notes).

    Matched on surname plus first initial, and deliberately **one-directional**:
    APA7 permits citing a subset of a long author list — the classifier prompt
    says so explicitly — so extra names in the record are not a discrepancy. A
    name in the *document* that the record does not have is one.

    The initial is compared only when both sides carry one, so `Müller` cited
    without a given name still matches `Müller, Anna`.

    This is the part the previous first-author-surname-only check missed: a
    document citing `Singhal, W.` for a paper by `Singhal, Bharat` passed it.
    """
    if not ref_authors or not meta_authors:
        return False, ["Autorenangaben fehlen auf einer der beiden Seiten."]

    known: dict[str, set[str]] = {}
    for author in meta_authors:
        key = normalize_title(surname(str(author)))
        if key:
            known.setdefault(key, set()).update(given_initials(str(author)))

    notes: list[str] = []
    for author in ref_authors:
        name = str(author)
        key = normalize_title(surname(name))
        if not key:
            continue
        if key not in known:
            notes.append(f"Autor {name!r} fehlt in den gefundenen Metadaten.")
            continue
        ini = initial(name)
        # "" among the known initials means the record lists that surname
        # without a given name — nothing to contradict.
        if ini and ini not in known[key] and "" not in known[key]:
            listed = ", ".join(sorted(i.upper() for i in known[key] if i))
            notes.append(
                f"Autor {name!r}: Initial passt nicht zu den Metadaten ({listed})."
            )
    return (not notes), notes


# Every dash variant PDFs and metadata records use for ranges.
_ANY_DASH = re.compile(r"[‐-―−-]+")
_PAGE_RANGE = re.compile(r"(\d+)\s*-\s*(\d+)")


def _normalize_detail(value: object) -> str:
    text = str(value if value is not None else "").strip()
    if not text:
        return ""
    return "".join(_ANY_DASH.sub("-", text).split()).casefold()


def _page_range(value: object) -> Optional[tuple[str, str]]:
    """First and last page, or None when the value states no range.

    Only a genuine range counts. A bare number is ambiguous in both directions:
    the extractor frequently misfiles the *issue* number here (`2, S. 155-172`
    is issue 2, pages 155-172), and CrossRef sometimes records only the first
    page. Comparing either against a range produced false notes on 8 of 126
    references, so anything that is not a range is treated as "no page
    information" and silently skipped.
    """
    match = _PAGE_RANGE.search(_ANY_DASH.sub("-", str(value if value is not None else "")))
    return (match.group(1), match.group(2)) if match else None


def detail_discrepancies(
    ref_volume: object, ref_pages: object, meta: dict
) -> list[str]:
    """Differences in the citation's *detail* fields, in a fixed format:

        Band: Dokument 33, Nachweis 35

    Reported only when both sides carry a comparable value. These never decide
    the verdict. The question this application answers is "does this source
    exist?", and a wrong volume number is a citation error, not a fabricated
    source — mixing the two would make a 126-entry report unreadable. The fixed
    format keeps the entry decomposable for a later forensic pass.
    """
    out: list[str] = []

    doc_volume = _normalize_detail(ref_volume)
    api_volume = _normalize_detail(meta.get("volume"))
    if doc_volume and api_volume and doc_volume != api_volume:
        out.append(
            f"Band: Dokument {str(ref_volume).strip()}, "
            f"Nachweis {str(meta.get('volume')).strip()}"
        )

    meta_pages = meta.get("page") or meta.get("pages")
    doc_pages, api_pages = _page_range(ref_pages), _page_range(meta_pages)
    if doc_pages and api_pages and doc_pages != api_pages:
        out.append(
            f"Seiten: Dokument {str(ref_pages).strip()}, "
            f"Nachweis {str(meta_pages).strip()}"
        )
    return out


@dataclass(frozen=True)
class MatchVerdict:
    """The record unambiguously *is* the cited source. `notes` carries detail
    differences that do not change that (see `detail_discrepancies`)."""

    reasoning: str
    notes: list[str] = field(default_factory=list)


def verify_match(ref: dict, meta: dict, *, threshold: float) -> Optional[MatchVerdict]:
    """Verdict when the found metadata cleanly describes the cited source,
    else None — in which case the caller falls back to the LLM.

    All three must hold: title similarity at or above `threshold`, identical
    year, and every cited author present in the record. The asymmetry is
    deliberate — a false "verified" costs the reviewer's trust, a false
    fall-through costs one LLM call.

    Both sides are plain dicts so this module stays independent of the graph
    layer; `ref` is a `Reference` model dump.
    """
    ratio = title_ratio(str(ref.get("title") or ""), str(meta.get("title") or ""))
    if ratio < threshold:
        return None

    ref_year, meta_year = ref.get("year"), meta.get("year")
    try:
        if ref_year is None or meta_year is None or int(ref_year) != int(meta_year):
            return None
    except (TypeError, ValueError):
        return None

    ref_authors = [str(a) for a in (ref.get("authors") or []) if a]
    meta_authors = [str(a) for a in (meta.get("authors") or []) if a]
    if not authors_match(ref_authors, meta_authors)[0]:
        return None

    return MatchVerdict(
        reasoning=(
            f"Deterministisch verifiziert: Titel stimmt überein "
            f"(Ähnlichkeit {ratio:.2f}), Jahr {ref_year} identisch, "
            f"alle {len(ref_authors)} Autorenangaben in den Metadaten belegt."
        ),
        notes=detail_discrepancies(ref.get("volume"), ref.get("pages"), meta),
    )


def verify_identified_match(
    ref: dict, meta: dict, *, threshold: float, source: str = "den DOI"
) -> Optional[MatchVerdict]:
    """Verdikt für einen Nachweis, dessen **Identität schon feststeht** — der
    Datensatz wurde über den DOI oder die zitierte Adresse geholt, nicht über
    eine Suche. `source` benennt den Weg in der Begründung.

    Damit verschiebt sich die Frage: Bei `verify_match` lautet sie "ist dieser
    Suchtreffer überhaupt die zitierte Quelle?", weshalb dort jeder zitierte
    Autor belegt sein muss. Hier ist sie beantwortet, bevor der Abgleich
    beginnt — ein DOI zeigt auf genau ein Werk, und eine im Dokument genannte
    Adresse ist die Fundstelle, die die Arbeit selbst behauptet. Übrig bleibt
    die Frage, ob die Angaben im Dokument dazu passen. Abweichende Jahre und fehlende Autoren
    sind dann Zitierfehler *oder* Lücken im Nachweis (CrossRef führt gerade bei
    Konferenzbeiträgen regelmässig nur den ersten Autor, manchmal gar keinen)
    und werden als Hinweise vermerkt, statt das Verdikt zu kippen.

    Der Titel bleibt hart: weicht er ab, zeigt der DOI auf etwas anderes als
    das, was zitiert wurde — genau der Fall, den ein Modell ansehen soll.
    """
    ratio = title_ratio(str(ref.get("title") or ""), str(meta.get("title") or ""))
    if ratio < threshold:
        return None

    notes = detail_discrepancies(ref.get("volume"), ref.get("pages"), meta)

    ref_year, meta_year = ref.get("year"), meta.get("year")
    if ref_year and meta_year and str(ref_year) != str(meta_year):
        notes.append(f"Jahr: Dokument {ref_year}, Nachweis {meta_year}")

    ref_authors = [str(a) for a in (ref.get("authors") or []) if a]
    meta_authors = [str(a) for a in (meta.get("authors") or []) if a]
    if ref_authors and meta_authors:
        ok, problems = authors_match(ref_authors, meta_authors)
        if not ok:
            notes.append(f"Autoren: {len(problems)} Angabe(n) nicht im Nachweis belegt")
    elif ref_authors and not meta_authors:
        notes.append("Autoren: der Nachweis führt keine Autoren")

    return MatchVerdict(
        reasoning=(
            f"Deterministisch verifiziert über {source}: Titel stimmt überein "
            f"(Ähnlichkeit {ratio:.2f})."
        ),
        notes=notes,
    )


def pick_unambiguous(
    ref_title: str,
    candidates: list[dict],
    *,
    threshold: float,
    margin: float,
) -> int | None:
    """Index of the one candidate that unambiguously matches, else None.

    Unambiguous means both: the best title similarity clears `threshold`, and it
    leads the runner-up by at least `margin`. The margin is the important half —
    it is what stops two equally plausible hits from being settled by a coin
    flip. Those are exactly the cases the LLM picker exists for, so they are
    handed back to it.

    The returned index addresses `candidates` as given. Callers that dedupe
    first must therefore pass the deduped list.
    """
    if not normalize_title(ref_title) or not candidates:
        return None

    ratios = [title_ratio(ref_title, str(c.get("title") or "")) for c in candidates]
    best_i = max(range(len(ratios)), key=ratios.__getitem__)
    best = ratios[best_i]
    if best < threshold:
        return None

    runner_up = max((r for i, r in enumerate(ratios) if i != best_i), default=0.0)
    if best - runner_up < margin:
        return None
    return best_i
