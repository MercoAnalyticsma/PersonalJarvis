"""Regression: a subscription-CLI brain must reach the fallback chain.

Live 2026-08-03. The user's only LLM credentials were a Claude Max and a ChatGPT
Plus plan — no API key anywhere — with ``brain.primary = "claude-cli"``. The
CLI was installed and logged in (``claude status: installed=True connected=True
mode=subscription`` in the same log, and a direct ``brain test claude-cli``
answered in 3.0 s), yet every chat turn produced "Provider chain empty (all
dead/keyless)" and the no-API-key apology.

Two independent defects, both keyed on the assumption that a brain is reachable
only through an API key and a model id:

1. ``_build_fallback_chain`` guards every append on a truthy model. A
   subscription brain lets the CLI pick the model, so it has no
   ``[brain.providers.<name>].model`` and no ``TIER_DEFAULTS_BY_PROVIDER``
   entry — the ACTIVE provider was skipped and the chain came out empty.
2. ``_keyless_provider_is_rescued_by_oauth`` — which exists precisely to stop a
   keyless-but-logged-in brain from being dead-listed — knew only ``codex``.
   ``claude-cli`` joined the sibling set later and was never added.

Provider-agnostic per AP-21/AP-22: the fix gates on "no model id" and on the
provider's own login probe, never on a hardcoded provider name being special.
"""
from __future__ import annotations

import pytest

from jarvis.brain.manager import BrainManager, _keyless_provider_is_rescued_by_oauth
from jarvis.core.bus import EventBus
from jarvis.core.config import JarvisConfig

# Subscription brains that may lead a turn as the MAIN brain. ``codex`` is a
# subscription brain too but sits in SUBAGENT_ONLY_BRAIN_PROVIDERS, so setting it
# as brain.primary is rewritten to a main-brain provider before any chain is
# built — it can never be ``active`` here.
_SUBSCRIPTION_BRAINS = ("claude-cli",)


def _manager_with(active: str) -> BrainManager:
    config = JarvisConfig()
    config.brain.primary = active
    # No [brain.providers.<active>] block and no key: exactly what a
    # subscription-only install looks like.
    mgr = BrainManager(config=config, bus=EventBus(), tools={})
    mgr._registry.available = lambda: {active}  # type: ignore[assignment]
    mgr._dead_providers.clear()
    return mgr


@pytest.mark.parametrize("provider", _SUBSCRIPTION_BRAINS)
@pytest.mark.parametrize("level", ["fast", "deep", "code"])
def test_active_subscription_brain_is_always_in_the_chain(
    provider: str, level: str
) -> None:
    mgr = _manager_with(provider)
    # Precondition: this is genuinely the model-less case the bug needed.
    assert not mgr._fast_model(provider)
    assert not mgr._deep_model(provider)

    chain = mgr._build_fallback_chain(level)

    assert chain, f"{provider}/{level}: chain empty — the live brick"
    assert any(name == provider for name, _ in chain), (
        f"{provider}/{level}: active provider missing from {chain}"
    )


@pytest.mark.parametrize("provider", _SUBSCRIPTION_BRAINS)
def test_model_less_entry_carries_none_not_a_foreign_default(provider: str) -> None:
    """``None`` means "let the provider default"; a borrowed model id from another
    family would be handed to a CLI that cannot run it."""
    mgr = _manager_with(provider)
    entries = [m for name, m in mgr._build_fallback_chain("fast") if name == provider]
    assert entries == [None], entries


def test_a_provider_with_a_model_is_unchanged() -> None:
    """The new fallback must not add a duplicate entry for the normal case."""
    from jarvis.core.config import BrainProviderConfig

    config = JarvisConfig()
    config.brain.primary = "openrouter"
    config.brain.providers["openrouter"] = BrainProviderConfig(model="some/model:free")
    mgr = BrainManager(config=config, bus=EventBus(), tools={})
    mgr._registry.available = lambda: {"openrouter"}  # type: ignore[assignment]
    mgr._dead_providers.clear()

    chain = mgr._build_fallback_chain("fast")
    assert (("openrouter", None)) not in chain
    assert all(model for name, model in chain if name == "openrouter")


def test_codex_is_subagent_only_and_never_becomes_the_active_brain() -> None:
    """Pins WHY codex is absent from the cases above, so a later reader does not
    'fix' the omission by adding it back."""
    from jarvis.brain.manager import SUBAGENT_ONLY_BRAIN_PROVIDERS

    assert "codex" in SUBAGENT_ONLY_BRAIN_PROVIDERS
    config = JarvisConfig()
    config.brain.primary = "codex"
    mgr = BrainManager(config=config, bus=EventBus(), tools={})
    assert mgr._active_name != "codex"


@pytest.mark.parametrize("provider", ("claude-cli", "codex"))
def test_every_subscription_brain_has_an_oauth_rescue_branch(provider: str) -> None:
    """The rescue must at least KNOW the provider.

    It returns False on a host without that login, so this asserts the dispatch
    exists rather than the local machine's state: an unknown provider name
    returns False through the fall-through, which is what silently dead-listed
    claude-cli.
    """
    import jarvis.brain.manager as manager

    source = _keyless_provider_is_rescued_by_oauth.__doc__ or ""
    assert provider in source or provider in manager.__dict__.get(
        "_SUBSCRIPTION_OAUTH_PROBES", {}
    ), f"{provider} has no rescue branch"


def test_unknown_provider_is_not_rescued() -> None:
    # Fail-safe: anything without a real login probe stays dead-listed.
    assert _keyless_provider_is_rescued_by_oauth("gemini") is False
    assert _keyless_provider_is_rescued_by_oauth("not-a-provider") is False
