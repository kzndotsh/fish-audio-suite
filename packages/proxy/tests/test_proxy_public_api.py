"""The proxy's public surface: what each module exports and what the types promise."""

from __future__ import annotations

import dataclasses
import importlib
import typing
from collections.abc import Iterator
from types import ModuleType

import pytest
from fastapi.testclient import TestClient
from proxy_helpers import WAV_UPLOAD, AsrJson, capture_upstream
from starlette.requests import Request

from fish_audio_suite_kit import AsrFormat
from fish_audio_suite_proxy.audio import (
    SUPPORTED_FORMATS,
    ClientFormat,
    client_format,
    fish_audio_format,
)
from fish_audio_suite_proxy.errors import (
    FishProviderError,
    ProxyError,
    proxy_error_response,
)
from fish_audio_suite_proxy.request_body import decode_audio_b64
from fish_audio_suite_proxy.server import app
from fish_audio_suite_proxy.settings import ProxySettings
from fish_audio_suite_proxy.speech import (
    PackedTts,
    SpeechControls,
)
from fish_audio_suite_proxy.transcribe import (
    ASR_FORMATS,
    InboundAsr,
    ProAsrOptions,
)
from fish_audio_suite_proxy.upstream import RetryPolicy

_MODULES = (
    "audio",
    "body_limit",
    "errors",
    "models",
    "phrases",
    "request_body",
    "server",
    "settings",
    "speech",
    "transcribe",
    "upstream",
)


def _module(name: str) -> ModuleType:
    return importlib.import_module(f"fish_audio_suite_proxy.{name}")


def _exports(module: ModuleType) -> list[str]:
    # The private-type check below reads each module's __all__ to know what is public.
    declared: object = vars(module).get("__all__")
    assert isinstance(declared, list), f"{module.__name__} has no __all__"
    # By convention a module's __all__ is a list of names.
    return typing.cast(list[str], declared)


def _type_names(annotation: object) -> Iterator[str]:
    if isinstance(annotation, type):
        yield annotation.__name__
    for argument in typing.get_args(annotation):
        yield from _type_names(argument)


def _public_callables_and_classes() -> Iterator[tuple[str, object]]:
    for name in _MODULES:
        module = _module(name)
        for item in _exports(module):
            value = getattr(module, item)
            if callable(value) and not item.isupper():
                yield f"{name}.{item}", value


def _hints(value: object) -> dict[str, object]:
    """Resolved annotations of a function, or of a dataclass's fields."""
    if isinstance(value, type) and not dataclasses.is_dataclass(value):
        return {}
    try:
        return dict(typing.get_type_hints(value))
    except TypeError:
        return {}


@pytest.mark.parametrize(("label", "value"), list(_public_callables_and_classes()))
def test_no_public_signature_mentions_a_private_type(label: str, value: object) -> None:
    hints = _hints(value)
    for key, annotation in hints.items():
        for type_name in _type_names(annotation):
            assert not type_name.startswith("_"), f"{label} {key} uses private type {type_name}"


def test_the_handler_sends_a_proxy_error_with_its_status() -> None:
    error = ProxyError(400, "reference audio is empty")
    response = proxy_error_response(Request({"type": "http"}), error)
    assert response.status_code == 400
    assert response.body == (
        b'{"error":{"code":400,"message":"reference audio is empty",'
        b'"type":"invalid_request_error"}}'
    )
    other = proxy_error_response(Request({"type": "http"}), RuntimeError("boom"))
    assert other.status_code == 500
    with pytest.raises(ProxyError):
        decode_audio_b64("", field="reference audio")


def test_the_audio_decoder_names_the_field_it_read() -> None:
    with pytest.raises(ProxyError, match=r"^audio .*empty"):
        decode_audio_b64(None, field="audio")
    with pytest.raises(ProxyError, match=r"^audio .*base64"):
        decode_audio_b64("!!!!", field="audio")
    with pytest.raises(ProxyError, match=r"^input_audio .*empty") as caught:
        decode_audio_b64("  ", field="input_audio")
    assert caught.value.status == 400
    assert decode_audio_b64(b"RIFF", field="audio") == b"RIFF"


@pytest.mark.parametrize(
    "instance",
    [
        SpeechControls("s2.1-pro", 1.0, 0.0, "mp3", "normal", 200, 50),
        PackedTts({}, {"json": {}}, "audio/mpeg"),
        InboundAsr(b"x", "a.wav", "audio/wav", None, "", "json", (), ProAsrOptions()),
        RetryPolicy(),
        ProxySettings(),
    ],
)
def test_the_public_value_types_are_frozen_and_slotted(instance: object) -> None:
    assert dataclasses.is_dataclass(instance)
    assert not hasattr(instance, "__dict__")
    field_name = dataclasses.fields(instance)[0].name
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(instance, field_name, None)


def test_formats_the_client_may_ask_for_and_the_format_fish_makes() -> None:
    assert set(SUPPORTED_FORMATS) == set(typing.get_args(ClientFormat))
    assert fish_audio_format("pcm16") == "pcm"
    for fmt in ("mp3", "opus", "pcm", "wav"):
        assert fish_audio_format(typing.cast(ClientFormat, fmt)) == fmt
    assert client_format(" PCM16 ") == "pcm16"
    assert client_format("aac") is None


# The reply each transcription format gets: its media type and how its body starts.
_ASR_REPLIES = {
    "json": ("application/json", '{"text":'),
    "text": ("text/plain", "hello there"),
    "srt": ("application/x-subrip", "1\n00:00:00,000 --> "),
    "verbose_json": ("application/json", '{"task":"transcribe"'),
    "vtt": ("text/vtt", "WEBVTT"),
}


def test_every_asr_format_in_any_case_gets_its_own_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    assert typing.get_args(AsrFormat) == ASR_FORMATS
    assert set(_ASR_REPLIES) == set(ASR_FORMATS)
    capture_upstream(monkeypatch, AsrJson())
    with TestClient(app) as client:

        def reply(fmt: str | None) -> tuple[str, str]:
            data = {} if fmt is None else {"response_format": fmt}
            r = client.post("/v1/audio/transcriptions", files=WAV_UPLOAD, data=data)
            assert r.status_code == 200, r.text
            return r.headers["content-type"], r.text

        for name, (media, start) in _ASR_REPLIES.items():
            media_type, text = reply(f" {name.upper()} ")
            assert media_type.startswith(media), name
            assert text.startswith(start), name
        # A missing or blank format is json.
        assert reply(None)[1] == reply(" ")[1] == '{"text":"hello there"}'
        refused = client.post(
            "/v1/audio/transcriptions", files=WAV_UPLOAD, data={"response_format": "xml"}
        )
    assert refused.status_code == 400
    assert refused.json()["error"]["message"].startswith("unsupported response_format")


def test_a_parsed_fish_error_becomes_a_provider_error_with_its_own_status() -> None:
    response = FishProviderError(429, "slow down").response()
    assert response.status_code == 429
    assert response.body == (
        b'{"error":{"code":429,"message":"slow down","type":"provider_error",'
        b'"metadata":{"provider_name":"fish-audio"}}}'
    )
