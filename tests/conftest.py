"""Keep tests independent of the machine they run on.

Codespaces (and some shells) export your API keys and settings as environment variables.
Settings() reads environment variables even when tests skip the .env file, so a test that
expects "no key" would see your real key. This removes every app setting from the
environment for the duration of each test."""
import os

import pytest

from app.config import Settings

_SETTING_NAMES = {name.upper() for name in Settings.model_fields}


@pytest.fixture(autouse=True)
def _isolate_settings_env(monkeypatch):
    for key in list(os.environ):
        if key.upper() in _SETTING_NAMES:
            monkeypatch.delenv(key, raising=False)
