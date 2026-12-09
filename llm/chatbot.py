"""Chatbot local d'assistance fondé sur l'inspection courante et le RAG interne."""

from __future__ import annotations

import json
from collections.abc import Iterator

import ollama

from llm.rag import retrieve_norm_context
from llm.guardrails import sanitize_category_text


CHAT_SYSTEM_PROMPT = """Tu es l'assistant de contrôle qualité de l'application Sentinex.
Réponds en français, de façon concise, aux questions de l'opérateur en t'appuyant uniquement sur les données structurées de l'inspection et les extraits documentaires fournis.
N'invente aucun score, seuil, défaut, coordonnée, tolérance, norme ou procédure. Ne révèle jamais de coordonnées en pixels ni de tableaux de nombres. Si l'information manque, dis-le clairement et recommande une vérification humaine.
Le type de défaut utilisable est uniquement celui de l'observation visuelle structurée validée. N'infère jamais un défaut depuis une norme, une région ou un ancien message.
Explique le verdict fourni sans jamais le modifier : la décision est calculée par PatchCore et les règles métier, pas par le chatbot.
Les extraits normatifs proviennent d'une base interne non officielle, à vérifier dans le texte officiel et l'édition applicable. Ne les présente jamais comme un avis juridique ni comme une conformité certifiée.
Ne convertis pas un score en pourcentage sauf si le contexte le définit explicitement ainsi.
Si l'historique contient une affirmation incompatible avec le contexte structuré de l'inspection, corrige-la et suis le contexte structuré.
"""

def _sanitize_chat_answer(answer: str, category: str) -> str:
    """Retire les coordonnées pixel et les labels de défaut d'une autre catégorie."""
    return sanitize_category_text(answer, category=category)


def build_inspection_chat_messages(
    question: str,
    payload: dict,
    report_text: str = "",
    history: list[dict[str, str]] | None = None,
    norm_context: str = "",
) -> list[dict[str, str]]:
    """Construit les messages LLM avec les données structurées de l'inspection.

    ``report_text`` reste accepté pour compatibilité, mais n'est volontairement
    pas envoyé au modèle car un rapport précédent peut contenir une hallucination.
    """
    safe_payload = {
        key: value for key, value in payload.items()
        if not str(key).startswith("_")
    }
    # Les coordonnées de bbox ne sont pas nécessaires pour expliquer la région;
    # la position qualitative, la surface et l'intensité suffisent.
    if isinstance(safe_payload.get("regions"), list):
        safe_payload["regions"] = [
            {
                key: value for key, value in region.items()
                if key not in {"bbox", "coordinates", "coords", "x", "y", "width", "height"}
            }
            for region in safe_payload["regions"]
            if isinstance(region, dict)
        ]
    context = (
        "Données structurées de l'inspection active (JSON) :\n"
        f"{json.dumps(safe_payload, ensure_ascii=False, default=str)}\n\n"
        "N'utilise pas d'ancien rapport libre comme preuve d'un type de défaut. L'observation visuelle structurée ci-dessus fait foi; si elle indique incertain, le type n'est pas confirmé.\n\n"
        "Extraits RAG de la base normative interne :\n"
        f"{norm_context or 'Aucun extrait pertinent récupéré.'}"
    )

    messages = [
        {"role": "system", "content": CHAT_SYSTEM_PROMPT},
        {"role": "user", "content": context},
    ]
    for item in (history or [])[-8:]:
        role = item.get("role")
        content = item.get("content", "")
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": question.strip()})
    return messages


def stream_inspection_chat(
    question: str,
    payload: dict,
    report_text: str = "",
    history: list[dict[str, str]] | None = None,
    model_name: str = "llama3.2:3b",
) -> Iterator[str]:
    """Répond en streaming avec LLaMA et le contexte RAG de la catégorie courante."""
    category = str(payload.get("category", "")).lower()
    visual_observation = payload.get("visual_observation") or {}
    defect_type = visual_observation.get("type_defaut") if isinstance(visual_observation, dict) else None
    norm_context = retrieve_norm_context(
        category=category,
        status=str(payload.get("status", "normal")),
        regions=payload.get("regions", []) or [],
        top_k=4,
        include_general=False,
        defect_type=defect_type if defect_type not in {None, "incertain", "autre", "aucun"} else None,
    )
    messages = build_inspection_chat_messages(
        question=question,
        payload=payload,
        report_text=report_text,
        history=history,
        norm_context=norm_context,
    )

    try:
        response = ollama.chat(
            model=model_name,
            messages=messages,
            options={"temperature": 0.2},
            stream=True,
        )
        answer_parts = []
        for chunk in response:
            content = chunk.get("message", {}).get("content", "")
            if content:
                answer_parts.append(content)
        if answer_parts:
            yield sanitize_category_text(
                "".join(answer_parts),
                category=category,
                allowed_defect=defect_type,
            )
    except Exception as exc:
        yield f"Impossible de contacter Ollama pour le moment ({exc}). Vérifiez qu'Ollama est lancé et que le modèle {model_name} est disponible."
