"""Settings every test starts from, whatever the developer's shell or .env says."""

import pytest


@pytest.fixture(autouse=True)
def _no_clarifying_question(monkeypatch):
    """Many tests ask "what are my rights?", which the bot now answers with "what
    happened?". Tests of that behaviour switch it back on."""
    from app.whatsapp import config

    monkeypatch.setattr(config, "CLARIFY", False)


@pytest.fixture(autouse=True)
def _staff_screen_open_for_tests(monkeypatch):
    """Most tests drive the test tools; they open the staff screen the way a developer's
    machine does. The tests of the access rules turn this off."""
    from app.whatsapp import config

    monkeypatch.setattr(config, "STAFF_OPEN", True)
