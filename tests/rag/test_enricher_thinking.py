from pydantic_ai.models.test import TestModel

from app.core.config import settings
from app.rag.enrichment.multi_representation import MultiRepresentationEnricher


def test_enrichment_agent_asks_for_the_configured_thinking_level(monkeypatch) -> None:
    monkeypatch.setattr(settings, "INGEST_ENRICH_THINKING", "low")

    agent = MultiRepresentationEnricher()._build_agent(TestModel())

    assert agent.model_settings == {"thinking": "low"}


def test_enrichment_agent_does_not_leave_thinking_to_the_model_default() -> None:
    agent = MultiRepresentationEnricher()._build_agent(TestModel())

    assert agent.model_settings is not None
    assert "thinking" in agent.model_settings
