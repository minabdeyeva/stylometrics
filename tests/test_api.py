from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from stylometrics import api
from stylometrics.models import Document, TropeMatch, TropeReport


class FakePipeline:
    def __init__(self):
        self.calls = []

    def analyze_text(self, text, source_name="api", limit=None):
        self.calls.append((text, source_name, limit))
        match = TropeMatch(
            trope="metaphor",
            rule_id="metaphor.copular",
            sentence_id=0,
            token_ids=[0, 1, 2, 3],
            text="Her heart was a stone",
            head_id=3,
            confidence=0.74,
            evidence={},
            explanation="test",
            sentence_text="Her heart was a stone.",
        )
        report = TropeReport(matches=[match], meta={"sentences": 1})
        return SimpleNamespace(report=report, document=Document(sentences=[]), prepared=None)


@pytest.fixture
def client():
    fake = FakePipeline()
    api.app.dependency_overrides[api.get_pipeline] = lambda: fake
    try:
        yield TestClient(api.app), fake
    finally:
        api.app.dependency_overrides.clear()


def test_ping(client):
    c, _ = client
    response = c.get("/ping")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_analyze_success(client):
    c, fake = client
    response = c.post("/analyze", json={"text": "Her heart was a stone."})
    assert response.status_code == 200
    payload = response.json()
    assert payload["summary"]["total_matches"] == 1
    assert payload["tropes"]["metaphor"][0]["text"] == "Her heart was a stone"
    assert fake.calls == [("Her heart was a stone.", "api", None)]


def test_analyze_rejects_empty_text(client):
    c, _ = client
    assert c.post("/analyze", json={"text": "   "}).status_code == 400


def test_analyze_rejects_invalid_limit(client):
    c, _ = client
    assert c.post("/analyze", json={"text": "Hello.", "limit": 0}).status_code == 422


def test_rules_endpoint(client):
    c, fake = client
    fake.stylomizer = SimpleNamespace(
        describe_rules=lambda: [{"id": "simile.like_np"}],
        config=SimpleNamespace(thresholds={"simile": 0.55}),
    )
    response = c.get("/rules")
    assert response.status_code == 200
    assert response.json()["rules"] == [{"id": "simile.like_np"}]
