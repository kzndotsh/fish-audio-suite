"""Choosing a chat provider, and what goes on the wire for Experiential."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import Any, get_args

import httpx
import pytest

from fish_audio_suite_voice.llm.client import open_chat_backend
from fish_audio_suite_voice.llm.tune import (
    EXPERIENTIAL_API_BASE,
    LLM_PROVIDERS,
    OPENROUTER_API_BASE,
    KnownLlmProvider,
    LlmTune,
    llm_problem,
    provider_for_base,
)
from fish_audio_suite_voice.logutil.setup import configure_voice_logging

_ENV = (
    "FISH_LLM_PROVIDER",
    "FISH_LLM_BASE",
    "FISH_LLM_API_KEY",
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "EXPLABS_API_KEY",
    "FISH_LLM_MODEL",
    "FISH_LLM_MODEL_OPENROUTER",
    "FISH_LLM_MODEL_EXPERIENTIAL",
    "FISH_LLM_REASONING_EFFORT",
    "FISH_LLM_SERVICE_TIER",
)


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_the_default_is_openrouter_and_never_reads_the_experiential_key(
    env: pytest.MonkeyPatch,
) -> None:
    env.setenv("OPENROUTER_API_KEY", "or-key")
    env.setenv("EXPLABS_API_KEY", "xpl-key")
    tune = LlmTune.from_env()
    assert tune.provider == "openrouter"
    assert tune.backend == "openrouter"
    assert tune.base == OPENROUTER_API_BASE
    assert tune.api_key == "or-key"


@pytest.mark.parametrize(
    ("base", "backend"),
    [
        (OPENROUTER_API_BASE, "openrouter"),
        ("https://eu.openrouter.ai/api/v1", "openrouter"),
        ("https://api.example.com/v1", "openai"),
        (EXPERIENTIAL_API_BASE, "openai"),
        ("http://localhost:11434/v1", "openai"),
        ("https://example.test/openrouter.ai", "openai"),
    ],
)
def test_a_tune_built_in_code_takes_its_backend_from_the_base(base: str, backend: str) -> None:
    # A caller who sets only the base must not send OpenRouter SDK traffic to another host.
    tune = LlmTune(base=base, api_key="k", model="m")
    assert tune.backend == backend
    assert tune.uses_openrouter_sdk is (backend == "openrouter")


def test_naming_experiential_picks_its_base_key_and_model(env: pytest.MonkeyPatch) -> None:
    env.setenv("FISH_LLM_PROVIDER", "Experiential")
    env.setenv("EXPLABS_API_KEY", "xpl-key")
    env.setenv("OPENROUTER_API_KEY", "or-key")
    env.setenv("OPENAI_API_KEY", "oa-key")
    env.setenv("FISH_LLM_MODEL", "shared-model")
    env.setenv("FISH_LLM_MODEL_EXPERIENTIAL", "glm-5.3-flash-abliterated")
    tune = LlmTune.from_env()
    assert tune.provider == "experiential"
    assert tune.backend == "openai"
    assert tune.base == EXPERIENTIAL_API_BASE
    assert tune.api_key == "xpl-key"
    assert tune.model == "glm-5.3-flash-abliterated"


def test_each_providers_model_variable_lets_both_live_in_one_env(
    env: pytest.MonkeyPatch,
) -> None:
    env.setenv("FISH_LLM_MODEL_OPENROUTER", "vendor/or-model")
    env.setenv("FISH_LLM_MODEL_EXPERIENTIAL", "xp-model")
    env.setenv("FISH_LLM_MODEL", "fallback")
    assert LlmTune.from_env().model == "vendor/or-model"
    env.setenv("FISH_LLM_PROVIDER", "experiential")
    assert LlmTune.from_env().model == "xp-model"
    env.delenv("FISH_LLM_MODEL_EXPERIENTIAL")
    assert LlmTune.from_env().model == "fallback"


def test_a_base_on_the_experiential_host_is_experiential_without_naming_it(
    env: pytest.MonkeyPatch,
) -> None:
    env.setenv("FISH_LLM_BASE", "https://api.experientiallabs.ai/api/v1")
    env.setenv("EXPLABS_API_KEY", "xpl-key")
    env.setenv("OPENAI_API_KEY", "oa-key")
    tune = LlmTune.from_env()
    assert tune.provider == "experiential"
    assert tune.api_key == "xpl-key"


def test_a_key_never_goes_to_the_wrong_provider(env: pytest.MonkeyPatch) -> None:
    env.setenv("FISH_LLM_PROVIDER", "openrouter")
    env.setenv("FISH_LLM_BASE", "https://api.experientiallabs.ai/v1")
    env.setenv("OPENROUTER_API_KEY", "or-key")
    tune = LlmTune.from_env()
    assert tune.provider == "experiential"
    assert tune.api_key == ""


def test_an_explicit_key_wins_and_a_blank_one_falls_back(env: pytest.MonkeyPatch) -> None:
    env.setenv("FISH_LLM_PROVIDER", "experiential")
    env.setenv("EXPLABS_API_KEY", "xpl-key")
    env.setenv("FISH_LLM_API_KEY", "")
    assert LlmTune.from_env().api_key == "xpl-key"
    env.setenv("FISH_LLM_API_KEY", "explicit")
    assert LlmTune.from_env().api_key == "explicit"


def test_any_other_server_uses_the_openai_key_and_is_custom(env: pytest.MonkeyPatch) -> None:
    env.setenv("FISH_LLM_BASE", "https://llm.example.test/v1")
    env.setenv("OPENAI_API_KEY", "oa-key")
    env.setenv("EXPLABS_API_KEY", "xpl-key")
    tune = LlmTune.from_env()
    assert tune.provider == "custom"
    assert tune.backend == "openai"
    assert tune.api_key == "oa-key"


def test_an_unknown_provider_warns_and_falls_back_while_custom_is_quiet(
    env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    env.setenv("FISH_LLM_PROVIDER", "nope")
    assert LlmTune.from_env().provider == "openrouter"
    assert "unknown FISH_LLM_PROVIDER" in capsys.readouterr().err
    env.setenv("FISH_LLM_PROVIDER", "custom")
    env.setenv("FISH_LLM_BASE", "https://llm.example.test/v1")
    assert LlmTune.from_env().provider == "custom"
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    ("base", "expected"),
    [
        ("https://api.experientiallabs.ai/v1", "experiential"),
        ("https://experientiallabs.ai/v1", "experiential"),
        ("https://openrouter.ai/api/v1", "openrouter"),
        ("https://experientiallabs.ai.evil.test/v1", None),
        ("https://evil.test/experientiallabs.ai", None),
        ("https://notexperientiallabs.ai/v1", None),
        ("http://[::1", None),
    ],
)
def test_the_provider_comes_from_the_host_only(base: str, expected: str | None) -> None:
    found = provider_for_base(base)
    assert (found.name if found else None) == expected


def test_reasoning_effort_is_validated(
    env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert LlmTune.from_env().reasoning_effort == ""
    env.setenv("FISH_LLM_REASONING_EFFORT", " LOW ")
    assert LlmTune.from_env().reasoning_effort == "low"
    env.setenv("FISH_LLM_REASONING_EFFORT", "turbo")
    assert LlmTune.from_env().reasoning_effort == ""
    assert "FISH_LLM_REASONING_EFFORT" in capsys.readouterr().err


def test_service_tier_is_validated(
    env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert LlmTune.from_env().service_tier == ""
    env.setenv("FISH_LLM_SERVICE_TIER", " Ultrafast ")
    assert LlmTune.from_env().service_tier == "ultrafast"
    env.setenv("FISH_LLM_SERVICE_TIER", "turbo")
    assert LlmTune.from_env().service_tier == ""
    assert "FISH_LLM_SERVICE_TIER" in capsys.readouterr().err


def _experiential_tune(**kw: Any) -> LlmTune:
    fields: dict[str, Any] = {
        "base": EXPERIENTIAL_API_BASE,
        "api_key": "xpl_test",
        "model": "glm-5.3-flash-abliterated",
    }
    fields.update(kw)
    return LlmTune(**fields)


def _install(monkeypatch: pytest.MonkeyPatch, handler: Any) -> None:
    real = httpx.AsyncClient

    def chat_only(request: httpx.Request) -> httpx.Response:
        # The backend's connection warm-up is answered here, so tests see only chat calls.
        if request.method == "HEAD":
            return httpx.Response(200)
        return handler(request)

    def factory(**kwargs: Any) -> httpx.AsyncClient:
        return real(transport=httpx.MockTransport(chat_only), **kwargs)

    monkeypatch.setattr("fish_audio_suite_voice.llm.transports.httpx.AsyncClient", factory)


async def _collect(tune: LlmTune) -> str:
    async with open_chat_backend(tune) as backend:
        return "".join([tok async for tok in backend.stream([{"role": "user", "content": "hi"}])])


STREAM = (
    ": keep-alive\n\n"
    'data: {"choices":[{"delta":{"reasoning_content":"thinking it over"}}]}\n\n'
    ": keep-alive\n\n"
    'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
    'data: {"choices":[{"delta":{"content":" there"},"finish_reason":"stop"}]}\n\n'
    "data: [DONE]\n\n"
)


def test_the_request_matches_what_experiential_documents(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, text=STREAM, headers={"content-type": "text/event-stream"})

    _install(monkeypatch, handler)
    spoken = asyncio.run(_collect(_experiential_tune(reasoning_effort="low", nitro=True)))
    assert spoken == "Hello there"
    request = seen[0]
    assert str(request.url) == "https://api.experientiallabs.ai/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer xpl_test"
    body = json.loads(request.content)
    assert set(body) == {
        "messages",
        "model",
        "stream",
        "temperature",
        "max_tokens",
        "reasoning_effort",
    }
    assert body["reasoning_effort"] == "low"
    assert body["model"] == "glm-5.3-flash-abliterated"


def test_no_reasoning_field_is_sent_unless_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, text=STREAM)

    _install(monkeypatch, handler)
    asyncio.run(_collect(_experiential_tune()))
    assert "reasoning_effort" not in seen[0]


def test_a_spent_free_allowance_is_reported_with_its_code_and_not_retried(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[int] = []
    error = {"error": {"code": "insufficient_quota", "message": "free_limit_reached"}}

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(429, json=error)

    _install(monkeypatch, handler)
    assert asyncio.run(_collect(_experiential_tune())) == ""
    assert len(calls) == 1
    err = capsys.readouterr().err
    assert "HTTP 429" in err
    assert "free_limit_reached" in err


def test_the_gateway_headers_reach_the_debug_log(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_voice_logging(debug=1)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text=STREAM,
            headers={
                "x-request-id": "req-123",
                "x-gateway-provider": "experiential_cloud",
                "x-gateway-zdr": "true",
            },
        )

    _install(monkeypatch, handler)
    asyncio.run(_collect(_experiential_tune()))
    err = capsys.readouterr().err
    assert "request=req-123" in err
    assert "via=experiential_cloud" in err
    assert "zdr=true" in err


def test_a_named_provider_or_custom_host_never_gets_the_openrouter_sdk(
    env: pytest.MonkeyPatch,
) -> None:
    env.setenv("FISH_LLM_PROVIDER", "experiential")
    assert LlmTune.from_env().backend == "openai"
    env.delenv("FISH_LLM_PROVIDER")
    env.setenv("FISH_LLM_BASE", "https://proxy.example.test/v1")
    assert LlmTune.from_env().backend == "openai"


def test_a_named_providers_key_is_not_picked_up_for_a_plain_http_base(
    env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    env.setenv("EXPLABS_API_KEY", "xpl_from_env")
    env.setenv("FISH_LLM_BASE", "http://api.experientiallabs.ai/v1")
    tune = LlmTune.from_env()
    assert tune.provider == "experiential"
    assert tune.api_key == ""
    assert "not https" in capsys.readouterr().err


def test_an_explicit_key_still_goes_to_a_plain_http_named_base(env: pytest.MonkeyPatch) -> None:
    env.setenv("EXPLABS_API_KEY", "xpl_from_env")
    env.setenv("FISH_LLM_API_KEY", "explicit")
    env.setenv("FISH_LLM_BASE", "http://api.experientiallabs.ai/v1")
    assert LlmTune.from_env().api_key == "explicit"


def test_a_custom_http_base_keeps_its_key(env: pytest.MonkeyPatch) -> None:
    env.setenv("OPENAI_API_KEY", "local-key")
    env.setenv("FISH_LLM_BASE", "http://127.0.0.1:11434/v1")
    assert LlmTune.from_env().api_key == "local-key"


def test_the_startup_blockers_name_the_selected_providers_variables(
    env: pytest.MonkeyPatch,
) -> None:
    env.setenv("FISH_LLM_PROVIDER", "experiential")
    assert llm_problem(LlmTune.from_env()) == "FISH_LLM_API_KEY / EXPLABS_API_KEY missing"
    assert llm_problem(replace(LlmTune.from_env(), api_key="k")) == (
        "FISH_LLM_MODEL / FISH_LLM_MODEL_EXPERIENTIAL / FISH_LLM_MODEL missing"
    )
    env.setenv("FISH_LLM_PROVIDER", "openrouter")
    assert llm_problem(LlmTune.from_env()) == "FISH_LLM_API_KEY / OPENROUTER_API_KEY missing"
    assert llm_problem(replace(LlmTune.from_env(), api_key="k")) == (
        "FISH_LLM_MODEL / FISH_LLM_MODEL_OPENROUTER / FISH_LLM_MODEL missing"
    )
    env.setenv("FISH_LLM_PROVIDER", "custom")
    env.setenv("FISH_LLM_BASE", "http://127.0.0.1:11434/v1")
    assert llm_problem(LlmTune.from_env()) == "FISH_LLM_API_KEY / OPENAI_API_KEY missing"
    assert llm_problem(replace(LlmTune.from_env(), api_key="k")) == (
        "FISH_LLM_MODEL / FISH_LLM_MODEL missing"
    )
    assert llm_problem(replace(LlmTune.from_env(), api_key="k", model="m")) is None


def test_the_startup_blocker_does_not_name_a_key_a_plain_http_base_ignores(
    env: pytest.MonkeyPatch,
) -> None:
    env.setenv("FISH_LLM_BASE", "http://openrouter.ai/api/v1")
    env.setenv("OPENROUTER_API_KEY", "x")
    assert llm_problem(LlmTune.from_env()) == "FISH_LLM_API_KEY missing"


def test_the_provider_table_names_exactly_the_known_providers() -> None:
    assert tuple(provider.name for provider in LLM_PROVIDERS) == get_args(KnownLlmProvider)
