"""Interface avec le LLM via Ollama avec RAG et Streaming (Personne B)."""

import ollama
from llm.prompts import SYSTEM_PROMPT, get_user_prompt
from llm.rag import retrieve_norm_context
from llm.guardrails import sanitize_category_text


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
_CATEGORY_DEFECTS = {
    "bottle": {"broken_large", "broken_small", "contamination"},
    "cable": {
        "cut_inner_insulation", "cut_outer_insulation", "missing_wire",
        "missing_cable", "bent_wire", "cable_swap", "poke_insulation", "combined",
    },
    "leather": {"cut", "fold", "poke", "glue", "color"},
    "transistor": {"bent_lead", "cut_lead", "damaged_case", "misplaced"},
}
_VALID_LOCALISATIONS = {"centre", "haut", "bas", "gauche", "droite",
                        "haut-gauche", "haut-droite", "bas-gauche", "bas-droite"}


def _sanitize_vlm(parsed: dict, category: str | None = None) -> dict:
    """Nettoie la sortie VLM et refuse les défauts incompatibles avec la catégorie."""
    import re
    out = dict(parsed or {})
    # defaut_visible booléen
    dv = out.get("defaut_visible", None)
    out["defaut_visible"] = bool(dv) if isinstance(dv, bool) else None

    # type_defaut : rejeter schéma recopié (|, ..., ..., "ou"), inconnu -> incertain/aucun
    t = str(out.get("type_defaut", "") or "").strip().lower()
    if (not t) or ("|" in t) or ("..." in t) or (" ou " in t) or (t in ("autre", "aucun", "incertain", "?")):
        out["type_defaut"] = t if t == "aucun" else "incertain"
    elif (
        t not in _KNOWN_DEFECTS
        or category not in _CATEGORY_DEFECTS
        or t not in _CATEGORY_DEFECTS[category]
        or out["defaut_visible"] is not True
    ):
        out["type_defaut"] = "incertain"
    else:
        out["type_defaut"] = t
    if out["defaut_visible"] is False:
        out["type_defaut"] = "aucun"

    # Une description libre peut réintroduire un mauvais défaut même si le champ
    # structuré est valide. Pour éviter cette fuite, on la remplace par un texte
    # neutre construit à partir du type validé.
    if out["type_defaut"] in {"incertain", "autre"}:
        out["description"] = "Type de défaut non confirmé par l'observation visuelle."
    elif out["type_defaut"] == "aucun":
        out["description"] = "Aucun défaut visuel précis confirmé."
    elif out["type_defaut"] in _CATEGORY_DEFECTS.get(category, set()):
        out["description"] = f"Défaut visuel proposé par le VLM : {out['type_defaut']}. À confirmer par un opérateur."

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

    allowed_defects = sorted(_CATEGORY_DEFECTS.get(cat, set()))
    allowed_labels = ", ".join(allowed_defects) if allowed_defects else "incertain"
    vlm_prompt = (
        f"Tu es inspecteur qualité industriel. Image : une pièce '{cat}' sur une ligne de production.\n"
        f"Un détecteur d'anomalie a signalé une zone : {region_info}.\n"
        "Réponds en FRANÇAIS, factuellement, en regardant UNIQUEMENT ce qui est VISIBLE.\n"
        f"Pour cette catégorie, les seuls types autorisés sont : {allowed_labels}.\n"
        "N'utilise JAMAIS un type appartenant à une autre catégorie (ex. cut_inner_insulation est réservé aux câbles, pas au cuir).\n"
        "Si le défaut visible ne correspond pas clairement à un type autorisé, utilise \"incertain\". N'invente RIEN.\n"
        "Ne renvoie AUCUN chiffre, coordonnée ou liste numérique.\n"
        "Réponds UNIQUEMENT avec un objet JSON (sans texte autour) de la forme :\n"
        "{\n"
        "  \"defaut_visible\": true,\n"
        f"  \"type_defaut\": \"UNE valeur parmi : {allowed_labels}, aucun, incertain.\",\n"
        "  \"description\": \"une phrase factuelle courte\",\n"
        "  \"localisation\": \"centre|haut|bas|gauche|droite|...\",\n"
        "  \"confiance\": \"haute|moyenne|basse\",\n"
        "  \"elements_parasites\": \"texte|reflet|flou|fond|aucun\"\n"
        "}"
    )

    visual_desc = "Type de défaut non confirmé par l'observation visuelle."
    vlm_extra = {
        "defaut_visible": None,
        "type_defaut": "incertain",
        "description": visual_desc,
        "localisation": "?",
        "confiance": "basse",
    }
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
            vlm_extra = _sanitize_vlm(parsed, category=cat)
            visual_desc = vlm_extra.get("description", "").strip() or visual_desc
        else:
            # Une réponse libre ne peut pas prouver que le type correspond à la
            # catégorie : ne pas la transmettre comme un constat structuré.
            visual_desc = "Type de défaut non confirmé par l'observation visuelle (réponse VLM non structurée)."
        if not visual_desc or len(visual_desc) < 5:
            visual_desc = f"Anomalie visuelle possiblement présente sur la pièce {cat} (incertain)."
    except Exception:
        visual_desc = "Type de défaut non confirmé par l'observation visuelle (VLM indisponible)."
        vlm_extra["description"] = visual_desc

    # L'indexation RAG est faite après l'observation VLM et uniquement avec le
    # type validé pour la catégorie. Aucun défaut précis => aucun critère de défaut.
    norm_context = ""
    validated_defect = vlm_extra.get("type_defaut")
    if validated_defect not in {None, "incertain", "autre", "aucun"}:
        norm_context = retrieve_norm_context(
            category=cat,
            status=payload.get("status", "normal"),
            regions=regions,
            top_k=4,
            defect_type=validated_defect,
        )

    # La sortie structurée filtrée devient la source commune du rapport et du chat.
    payload["visual_observation"] = vlm_extra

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
        f"CATÉGORIE STRICTE : {cat}. Le seul type éventuellement utilisable est celui de l'observation VLM structurée et validée ci-dessus. "
        "N'infère jamais un type à partir du score, des régions ou d'un extrait normatif. Ne transforme pas une hypothèse visuelle en certitude.\n"
        "Concernant les NORMES : n'invente AUCUN numéro/édition/section. "
        "N'utilise QUE le CONTEXTE NORMATIF fourni ci-dessous. "
        "Si une info normative n'y figure pas : écris 'norme non précisée / à vérifier'. "
        "Cite [titre] uniquement des sections fournies. Source interne, pas une source juridique.\n"
        "Concernant le TYPE DE DÉFAUT : ne cite que le type VLM validé pour cette catégorie. "
        "Si le type vaut incertain ou si l'observation n'est pas structurée, écris 'type de défaut non confirmé'. "
        "Les normes ne constituent jamais une preuve qu'un défaut est présent.\n"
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
        report_parts = []
        for chunk in response:
            report_parts.append(chunk["message"].get("content", ""))
        report = sanitize_category_text(
            "".join(report_parts),
            category=str(cat).lower(),
            allowed_defect=validated_defect,
        )
        yield report
    except Exception as e:
        yield f"⚠️ Erreur de communication ({e})."