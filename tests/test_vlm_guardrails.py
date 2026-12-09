import numpy as np

from llm import model
from llm.guardrails import sanitize_category_text
from llm.model import _sanitize_vlm
from llm.rag import retrieve_norm_context


def test_leather_rejects_cable_defect_type_and_description():
    result = _sanitize_vlm(
        {
            "defaut_visible": True,
            "type_defaut": "cut_inner_insulation",
            "description": "Coupure de l'isolation intérieure visible.",
            "localisation": "haut-gauche",
            "confiance": "haute",
        },
        category="leather",
    )

    assert result["confiance"] == "basse"
    assert "non confirmé" in result["description"]
    assert "cut_inner_insulation" not in result["description"]


def test_leather_poke_is_kept_but_free_description_is_replaced():
    result = _sanitize_vlm(
        {
            "defaut_visible": True,
            "type_defaut": "poke",
            "description": "Coupure de l'isolation intérieure, confiance élevée.",
            "localisation": "haut-gauche",
            "confiance": "haute",
        },
        category="leather",
    )

    assert result["type_defaut"] == "poke"
    assert result["description"] == "Défaut visuel proposé par le VLM : poke. À confirmer par un opérateur."
    assert "cut_inner_insulation" not in result["description"]


def test_rag_only_returns_exact_category_defect_rule():
    context = retrieve_norm_context(
        category="leather",
        status="anomalous",
        regions=[{"position": "haut-gauche"}],
        top_k=10,
        defect_type="poke",
    )

    assert "défaut poke" in context.lower()
    assert "défaut cut" not in context.lower()
    assert "Classe A" not in context


def test_stream_vlm_report_filters_wrong_type_and_raw_coordinates(monkeypatch):
    calls = []

    def fake_ollama_chat(**kwargs):
        calls.append(kwargs)
        if kwargs["messages"][0]["role"] == "user":
            return {
                "message": {
                    "content": (
                        '{"defaut_visible": true, "type_defaut": "poke", '
                        '"description": "cut_inner_insulation visible", '
                        '"localisation": "haut-gauche", "confiance": "haute"}'
                    )
                }
            }
        return iter([
            {"message": {"content": "La zone est en haut à gauche, coordonnées de la bbox : 324, 687, 63, 80. "}},
            {"message": {"content": "Le défaut est cut_inner_insulation selon EN ISO 17235. Le verdict est REVIEW."}},
        ])

    monkeypatch.setattr(model.ollama, "chat", fake_ollama_chat)
    payload = {
        "category": "leather",
        "status": "anomalous",
        "anomaly_score": 0.84,
        "threshold": 0.25,
        "decision_label": "CONTRÔLE OPÉRATEUR (REVIEW)",
        "severity": "MEDIUM",
        "regions": [{"position": "haut-gauche", "area_pct": 2.0, "max_intensity": 0.8}],
    }

    report = "".join(model.stream_vlm(payload, np.zeros((32, 32, 3), dtype=np.uint8)))

    assert payload["visual_observation"]["type_defaut"] == "poke"
    assert "cut_inner_insulation" not in report
    assert "324" not in report
    assert "687" not in report
    assert "haut à gauche" in report
    assert "REVIEW" in report
    llm_prompt = calls[-1]["messages"][1]["content"]
    assert "Défaut visuel proposé par le VLM : poke" in llm_prompt
    assert "[Norme EN ISO 17235" in llm_prompt
    assert "Norme VDA" not in llm_prompt


def test_sanitizer_removes_bbox_tuple_without_brackets():
    response = (
        'La région suspecte est dans le coin bas-gauche du transistor. '
        'Son emplacement est indiqué comme suit : "324, 687, 63, 80".'
    )

    cleaned = sanitize_category_text(response, category="transistor")

    assert "bas-gauche" in cleaned
    assert "324" not in cleaned
    assert "687" not in cleaned
    assert "63, 80" not in cleaned
    assert "emplacement est indiqué comme suit" not in cleaned


def test_sanitizer_removes_coordinate_variants():
    for response in (
        "Zone détectée [324, 687, 63, 80].",
        "Zone détectée (324, 687, 63, 80).",
        "Zone détectée x=324, y=687, largeur=63, hauteur=80.",
    ):
        cleaned = sanitize_category_text(response, category="transistor")
        assert "324" not in cleaned
        assert "687" not in cleaned
        assert "63, 80" not in cleaned
