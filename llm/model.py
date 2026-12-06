"""Interface avec le LLM via Ollama avec RAG et Streaming (Personne B)."""

import ollama
from llm.prompts import SYSTEM_PROMPT, get_user_prompt
from llm.rag import retrieve_norm_context


def stream_llm(payload: dict, model_name: str = "llama3.2:3b"):
    """Générateur qui produit la réponse du LLM mot par mot en streaming.
    
    Intègre le RAG : récupère automatiquement le contexte normatif
    pertinent (norme IPC, ISO, etc.) avant d'appeler le LLM.
    """
    # Nettoyage des clés internes
    safe_payload = {k: v for k, v in payload.items() if not str(k).startswith("_")}

    # ── RAG : récupération du contexte normatif ──────────────────────────────
    norm_context = retrieve_norm_context(
        category=payload.get("category", ""),
        status=payload.get("status", "normal"),
        regions=payload.get("regions", []),
        top_k=2
    )

    # Construction du prompt enrichi avec le contexte normatif
    user_prompt = get_user_prompt(safe_payload, norm_context=norm_context)

    try:
        response = ollama.chat(
            model=model_name,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_prompt}
            ],
            options={"temperature": 0.2},
            stream=True
        )
        for chunk in response:
            yield chunk["message"]["content"]

    except Exception as e:
        yield f"⚠️ Erreur de communication avec le LLM ({e})."


def query_llm(payload: dict, model_name: str = "llama3.2:3b") -> str:
    """Version synchrone standard (pour les tests et le rapport PDF)."""
    return "".join(list(stream_llm(payload, model_name=model_name)))

import io
from PIL import Image


def _parse_vlm_json(s: str):
    """Essaie d'extraire un objet JSON {...} renvoyé par le VLM. None si impossible."""
    import json, re
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


# Types de défaut connus (MVTec `cable` + génériques). Sert à NETTOYER la sortie VLM.
_KNOWN_DEFECTS = {
    "cut_inner_insulation", "cut_outer_insulation", "missing_wire", "missing_cable",
    "bent_wire", "cable_swap", "poke_insulation", "combined",
    "broken_large", "broken_small", "contamination", "cut", "fold", "glue", "poke", "color",
    "bent_lead", "cut_lead", "damaged_case", "misplaced",
}
_VALID_LOCALISATIONS = {"centre", "haut", "bas", "gauche", "droite",
                        "haut-gauche", "haut-droite", "bas-gauche", "bas-droite"}


def _sanitize_vlm(parsed: dict) -> dict:
    """Nettoie la sortie VLM : pas de schéma recopié, type connu ou 'incertain', pas de chiffres."""
    import re
    out = dict(parsed or {})
    # defaut_visible booléen
    dv = out.get("defaut_visible", None)
    out["defaut_visible"] = bool(dv) if isinstance(dv, bool) else None

    # type_defaut : rejeter schéma recopié (|, ..., ..., "ou"), inconnu -> incertain/aucun
    t = str(out.get("type_defaut", "") or "").strip().lower()
    if (not t) or ("|" in t) or ("..." in t) or (" ou " in t) or (t in ("autre", "aucun", "incertain", "?")):
        # 'aucun'/'autre' sont valides ; sinon incertain
        out["type_defaut"] = t if t in ("aucun", "autre", "incertain") else "incertain"
    elif t not in _KNOWN_DEFECTS:
        out["type_defaut"] = "autre"     # type non reconnu -> pas de nom inventé
    else:
        out["type_defaut"] = t
    if out["defaut_visible"] is False:
        out["type_defaut"] = "aucun"

    # pas de chiffres/coordonnées dans la description
    desc = str(out.get("description", "") or "").strip()
    out["description"] = re.sub(r"[\[\(][\d\s\.,]+[\]\)]", "", desc).strip()

    # confiance
    c = str(out.get("confiance", "") or "").strip().lower()
    out["confiance"] = c if c in ("haute", "moyenne", "basse") else "basse"

    # localisation simple
    loc = str(out.get("localisation", "") or "").strip().lower()
    out["localisation"] = loc if loc in _VALID_LOCALISATIONS else (loc or "?")

    # si type non confirmé -> confiance au plus 'moyenne'
    if out["type_defaut"] in ("incertain", "autre"):
        out["confiance"] = "basse"
    return out


def stream_vlm(payload: dict, img_rgb, model_name: str = "llava", llm_model: str = "llama3.2:3b"):
    """Pipeline hybride VLM + LLM amélioré.

    VLM (défaut `llava`, fallback `moondream`) : décrit le défaut visible en FRANÇAIS,
    sortie JSON structurée, ancrée sur la région détectée, anti-hallucination, temp=0, PNG.
    LLM (`llm_model`) : rédige le rapport qualité FR + RAG normes.
    Le verdict (status / sévérité / décision) vient de PatchCore + règles, PAS du VLM.
    """
    import json, re

    # Hors-domaine : verdict non fiable, ne pas présenter comme un défaut.
    if payload.get("in_domain") is False:
        yield ("Image hors-domaine (in_domain=False) : conditions de prise de vue différentes "
               "des images d'entraînement. Résultat non fiable — reprendre la photo. "
               "Aucun diagnostic VLM fiable.")
        return

    norm_context = retrieve_norm_context(
        category=payload.get("category", ""),
        status=payload.get("status", "normal"),
        regions=payload.get("regions", []),
        top_k=2
    )

    pil_img = Image.fromarray(img_rgb)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")          # sans perte, meilleur que JPEG
    img_bytes = buf.getvalue()

    cat = payload.get("category", "piece")

    # Ancrage : infos du détecteur d'anomalie
    regions = payload.get("regions", []) or []
    if regions:
        region_info = "; ".join(
            f"{r.get('position','?')}, area={r.get('area_pct','?')}%, max_intensity={r.get('max_intensity','?')}"
            for r in regions[:3]
        )
    else:
        region_info = "aucune région précise fournie"

    vlm_prompt = (
        f"Tu es inspecteur qualité industriel. Image : une pièce '{cat}' sur une ligne de production.\n"
        f"Un détecteur d'anomalie a signalé une zone : {region_info}.\n"
        "Réponds en FRANÇAIS, factuellement, en regardant UNIQUEMENT ce qui est VISIBLE.\n"
        "N'invente RIEN. Si tu n'es pas sûr, mets \"incertain\". N'invente pas de défaut.\n"
        "Ne renvoie AUCUN chiffre, coordonnée ou liste numérique.\n"
        "Réponds UNIQUEMENT avec un objet JSON (sans texte autour) de la forme :\n"
        "{\n"
        "  \"defaut_visible\": true,\n"
        "  \"type_defaut\": \"UNE SEULE valeur : cut_inner_insulation, missing_wire, cut_outer_insulation, bent_wire, autre, aucun ou incertain. Ne PAS recopier ce schéma.\",\n"
        "  \"description\": \"une phrase factuelle courte\",\n"
        "  \"localisation\": \"centre|haut|bas|gauche|droite|...\",\n"
        "  \"confiance\": \"haute|moyenne|basse\",\n"
        "  \"elements_parasites\": \"texte|reflet|flou|fond|aucun\"\n"
        "}"
    )

    visual_desc = ""
    vlm_extra = {}
    vlm_images = [img_bytes]
    try:
        try:
            vlm_res = ollama.chat(
                model=model_name,
                messages=[{"role": "user", "content": vlm_prompt, "images": vlm_images}],
                options={"temperature": 0}
            )
        except Exception:
            # fallback sur un VLM léger si le principal n'est pas disponible
            vlm_res = ollama.chat(
                model="moondream",
                messages=[{"role": "user", "content": vlm_prompt, "images": vlm_images}],
                options={"temperature": 0}
            )
        raw = vlm_res["message"]["content"].strip()
        parsed = _parse_vlm_json(raw)
        if parsed:
            vlm_extra = _sanitize_vlm(parsed)
            visual_desc = vlm_extra.get("description", "").strip() or raw
        else:
            visual_desc = raw
            # nettoyage anti-coordonnées si pas de JSON
            visual_desc = re.sub(r"[\[\(][\d\s\.,]+[\]\)]", "", visual_desc).strip()
        if not visual_desc or len(visual_desc) < 5:
            visual_desc = f"Anomalie visuelle possiblement présente sur la pièce {cat} (incertain)."
    except Exception:
        visual_desc = "Anomalie visuelle détectée par la caméra industrielle (description VLM indisponible)."

    extra = ""
    if vlm_extra:
        extra = ("\n- Observation VLM structurée (JSON, À VÉRIFIER) : "
                 + json.dumps(vlm_extra, ensure_ascii=False))

    user_prompt = (
        f"Voici le relevé d'inspection de la pièce :\n"
        f"- Catégorie : {cat}\n"
        f"- Statut : {payload.get('status')} (Score optique : {payload.get('anomaly_score')})\n"
        f"- Décision métier : {payload.get('decision_label')} (Sévérité : {payload.get('severity')})\n"
        f"- Observation visuelle directe du VLM : \"{visual_desc}\"\n"
        f"- Nombre de zones suspectes : {len(regions)}{extra}\n\n"
        "N'invente pas de défaut ni de norme ; si l'observation VLM est incertaine, dis-le. "
        "Le verdict (REJECT/REVIEW/PASS) vient du modèle + règles, pas du VLM.\n"
        "Concernant les NORMES : n'invente AUCUN numéro/édition/section. "
        "N'utilise QUE le CONTEXTE NORMATIF fourni ci-dessous. "
        "Si une info normative n'y figure pas : écris 'norme non précisée / à vérifier'. "
        "Cite [titre] uniquement des sections fournies. Source interne, pas une source juridique.\n"
        "Concernant le TYPE DE DÉFAUT : ne nomme un défaut (ex. missing_wire, cut_inner_insulation, pièce secondaire...) "
        "QUE s'il est réellement observé/visible. Si le VLM n'est pas sûr ou ne l'a pas confirmé : "
        "écris 'type de défaut non confirmé'. N'applique une règle normative liée à un défaut QUE si ce défaut est observé.\n"
        "Ne change JAMAIS le verdict/décision (decision_label, severity) : il vient du modèle + règles. "
        "N'utilise QUE les normes de la CATÉGORIE de la pièce.\n"
    )

    if norm_context:
        user_prompt += f"{norm_context}\n\n"

    user_prompt += (
        "En intégrant l'observation visuelle de la caméra et les normes applicables, "
        "rédige le rapport d'expertise qualité en français pour l'opérateur selon la structure obligatoire :\n"
        "- **VERDICT & NIVEAU DE RISQUE**\n"
        "- **DIAGNOSTIC TECHNIQUE**\n"
        "- **ACTIONS OPÉRATEUR RECOMMANDÉES**"
    )

    try:
        response = ollama.chat(
            model=llm_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            options={"temperature": 0.2},
            stream=True
        )
        for chunk in response:
            yield chunk["message"]["content"]
    except Exception as e:
        yield f"⚠️ Erreur de communication ({e})."