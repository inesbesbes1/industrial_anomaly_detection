"""Post-traitement déterministe des réponses générées par catégorie d'inspection."""

from __future__ import annotations

import re


DEFECT_TERMS = {
    "broken_large": ("broken_large", "grand éclat", "grosse casse"),
    "broken_small": ("broken_small", "petit éclat"),
    "contamination": ("contamination", "corps étranger"),
    "cut_inner_insulation": (
        "cut_inner_insulation", "coupure de l'isolation intérieure",
        "coupure de l'isolant intérieur", "isolation intérieure coupée",
    ),
    "cut_outer_insulation": (
        "cut_outer_insulation", "coupure de l'isolation extérieure",
        "coupure de l'isolant extérieur", "isolation extérieure coupée",
    ),
    "missing_wire": ("missing_wire", "fil manquant"),
    "missing_cable": ("missing_cable", "câble manquant"),
    "bent_wire": ("bent_wire", "fil plié", "fil tordu"),
    "cable_swap": ("cable_swap", "câbles inversés", "inversion de câble"),
    "poke_insulation": ("poke_insulation", "perforation de l'isolant"),
    "cut": ("défaut cut", "coupure", "coupé", "coupée", "cut"),
    "fold": ("défaut fold", "pli permanent", "pli"),
    "poke": ("défaut poke", "perforation", "trou"),
    "glue": ("défaut glue", "résidu de colle", "adhésif"),
    "color": ("défaut color", "variation chromatique", "défaut de couleur"),
    "bent_lead": ("bent_lead", "broche pliée"),
    "cut_lead": ("cut_lead", "broche coupée"),
    "damaged_case": ("damaged_case", "boîtier endommagé", "boîtier fissuré"),
    "misplaced": ("misplaced", "composant déplacé", "composant inversé"),
}

CATEGORY_DEFECTS = {
    "bottle": {"broken_large", "broken_small", "contamination"},
    "cable": {
        "cut_inner_insulation", "cut_outer_insulation", "missing_wire",
        "missing_cable", "bent_wire", "cable_swap", "poke_insulation", "combined",
    },
    "leather": {"cut", "fold", "poke", "glue", "color"},
    "transistor": {"bent_lead", "cut_lead", "damaged_case", "misplaced"},
}

_COORD_NUMBER = r"-?\d+(?:[.,]\d+)?"
_COORD_TUPLE_RE = re.compile(
    rf"(?<![\w.])(?:[\[(]\s*)?{_COORD_NUMBER}\s*[,;]\s*"
    rf"{_COORD_NUMBER}\s*[,;]\s*{_COORD_NUMBER}"
    rf"(?:\s*[,;]\s*{_COORD_NUMBER})?(?:\s*[\])])?(?![\w.])"
)
_LABELED_BBOX_RE = re.compile(
    rf"\b(?:x|left)\s*[:=]\s*{_COORD_NUMBER}\s*[,; ]+"
    rf"(?:y|top)\s*[:=]\s*{_COORD_NUMBER}\s*[,; ]+"
    rf"(?:w|width|largeur)\s*[:=]\s*{_COORD_NUMBER}\s*[,; ]+"
    rf"(?:h|height|hauteur)\s*[:=]\s*{_COORD_NUMBER}\b",
    re.IGNORECASE,
)


def sanitize_category_text(text: str, category: str, allowed_defect: str | None = None) -> str:
    """Retire coordonnées et affirmations de défaut incompatibles avec l'observation validée."""
    text = str(text or "")
    # Retire le bbox même si le LLM l'écrit en texte brut sans crochets, par
    # exemple : « emplacement indiqué comme suit : 324, 687, 63, 80 ».
    text = _LABELED_BBOX_RE.sub("", text)
    text = _COORD_TUPLE_RE.sub("", text)
    text = re.sub(
        r"(?:coordonn[ée]es?|coordinates?)\s*(?:de la r[ée]gion)?\s*[:=]?\s*\[\s*-?\d+(?:\s*[,;]\s*-?\d+){1,}\s*\]",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\[\s*-?\d+(?:\s*[,;]\s*-?\d+){1,}\s*\]", "", text)
    text = re.sub(
        r"\b(?:x|y|largeur|hauteur|width|height)\s*=\s*\d+(?:\.\d+)?\b",
        "",
        text,
        flags=re.IGNORECASE,
    )

    allowed = (
        {allowed_defect}
        if allowed_defect in DEFECT_TERMS
        and allowed_defect in CATEGORY_DEFECTS.get(category, set())
        else set()
    )
    disallowed_terms = [
        term
        for label, terms in DEFECT_TERMS.items()
        if label not in allowed
        for term in terms
    ]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    kept = []
    for sentence in sentences:
        lower = sentence.casefold()
        if any(
            re.search(rf"(?<!\w){re.escape(term.casefold())}(?!\w)", lower)
            for term in disallowed_terms
        ):
            continue
        kept.append(sentence)

    cleaned = " ".join(kept)
    cleaned = re.sub(
        r"(?:son\s+)?(?:coordonn[ée]es?(?:\s+de la r[ée]gion)?|coordinates?|emplacement(?:\s+est)? indiqué comme suit|indiqué comme suit)\s*[:=]?\s*[\"'“”‘’]*\s*(?=[\"'“”‘’]*[,.;!?]|$)",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"[\"'“”‘’]{2,}", "", cleaned)
    cleaned = re.sub(r"\b(?:par|aux|les|des|de|la|le)\s*[,:;]?\s*\.", ".", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+([,.;!?])", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" \t\n:;,-")
    return cleaned or "Le type de défaut n'est pas confirmé. Une vérification visuelle par un opérateur est nécessaire."
