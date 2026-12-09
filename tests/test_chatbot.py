from llm import chatbot


def test_build_messages_includes_inspection_context_and_excludes_internal_fields():
    messages = chatbot.build_inspection_chat_messages(
        question="Pourquoi ce verdict ?",
        payload={
            "category": "cable",
            "status": "anomalous",
            "anomaly_score": 0.84,
            "decision_label": "CONTRÔLE OPÉRATEUR (REVIEW)",
            "regions": [{"position": "haut-droite", "area_pct": 2.0, "bbox": [370, 264, 156, 177]}],
            "visual_observation": {"type_defaut": "incertain", "description": "Type non confirmé."},
            "_assessment": {"private": True},
        },
        report_text="Faux rapport : cut_inner_insulation aux coordonnées [370, 264, 156, 177].",
        history=[{"role": "user", "content": "Bonjour"}],
        norm_context="[IPC-A-620E] Extrait interne à vérifier.",
    )

    context = messages[1]["content"]
    assert '"anomaly_score": 0.84' in context
    assert "CONTRÔLE OPÉRATEUR" in context
    assert "Faux rapport" not in context
    assert "Extrait interne à vérifier" in context
    assert "_assessment" not in context
    assert "370" not in context
    assert messages[2] == {"role": "user", "content": "Bonjour"}
    assert messages[-1] == {"role": "user", "content": "Pourquoi ce verdict ?"}
    assert "sans jamais le modifier" in messages[0]["content"]


def test_stream_chat_uses_category_rag_and_streams_ollama(monkeypatch):
    calls = {}

    def fake_retrieve(**kwargs):
        calls["rag"] = kwargs
        return "Extrait normatif interne"

    def fake_chat(**kwargs):
        calls["chat"] = kwargs
        return iter([
            {"message": {"content": "Réponse "}},
            {"message": {"content": "test."}},
        ])

    monkeypatch.setattr(chatbot, "retrieve_norm_context", fake_retrieve)
    monkeypatch.setattr(chatbot.ollama, "chat", fake_chat)

    answer = "".join(chatbot.stream_inspection_chat(
        question="Où est la zone ?",
        payload={"category": "cable", "status": "normal", "regions": []},
        report_text="Rapport de test",
        history=[],
    ))

    assert answer == "Réponse test."
    assert calls["rag"]["category"] == "cable"
    assert calls["rag"]["include_general"] is False
    assert calls["chat"]["model"] == "llama3.2:3b"
    assert "Extrait normatif interne" in calls["chat"]["messages"][1]["content"]


def test_chat_reply_hides_pixel_coordinates_and_cross_category_defect():
    answer = chatbot._sanitize_chat_answer(
        "La pièce présente cut_inner_insulation aux coordonnées [370, 264, 156, 177]. "
        "La région suspecte est en haut à gauche.",
        "leather",
    )

    assert "cut_inner_insulation" not in answer
    assert "370" not in answer
    assert "haut à gauche" in answer


def test_chat_stream_removes_unbracketed_bbox_from_generated_answer(monkeypatch):
    def fake_chat(**kwargs):
        return iter([
            {"message": {"content": "La région suspecte est en bas-gauche, emplacement indiqué : "}},
            {"message": {"content": "324, 687, 63, 80."}},
        ])

    monkeypatch.setattr(chatbot.ollama, "chat", fake_chat)
    answer = "".join(chatbot.stream_inspection_chat(
        question="Où se trouve la région ?",
        payload={
            "category": "transistor",
            "status": "anomalous",
            "regions": [{"position": "bas-gauche", "bbox": [324, 687, 63, 80]}],
            "visual_observation": {"type_defaut": "incertain"},
        },
        report_text="Ancien rapport avec bbox [324, 687, 63, 80]",
    ))

    assert "bas-gauche" in answer
    assert "324" not in answer
    assert "687" not in answer
