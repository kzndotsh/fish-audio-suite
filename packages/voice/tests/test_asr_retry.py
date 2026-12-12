from __future__ import annotations

import asyncio
import json
import threading
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from fish_audio_suite_kit import FishHttpError
from fish_audio_suite_voice.asr.transcribe import AsrResult
from fish_audio_suite_voice.asr.transcribe import fish_asr as fish_asr_result
from fish_audio_suite_voice.logutil.setup import configure_voice_logging


async def fish_asr(*args: Any, **kwargs: Any) -> str:
    return (await fish_asr_result(*args, **kwargs)).text


class _FakeAsrResponse:
    def __init__(
        self,
        status_code: int,
        *,
        text: str = "",
        payload: Any = None,
    ) -> None:
        self.status_code = status_code
        self.text = text
        self.headers: dict[str, str] = {}
        self._payload = payload

    def json(self) -> Any:
        assert self._payload is not None
        return self._payload


class _FakeAsrClient:
    def __init__(self, outcomes: list[_FakeAsrResponse | Exception]) -> None:
        self._outcomes = list(outcomes)
        self.posts = 0

    async def __aenter__(self) -> _FakeAsrClient:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    async def post(self, *_args: object, **_kwargs: object) -> _FakeAsrResponse:
        self.posts += 1
        item = self._outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    mock = AsyncMock()
    monkeypatch.setattr("fish_audio_suite_voice.session.pause.asyncio.sleep", mock)
    return mock


def test_asr_language_cannot_inject_a_form_part(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class _RecordingClient(_FakeAsrClient):
        async def post(self, *_args: object, **kwargs: object) -> _FakeAsrResponse:
            seen.update(kwargs)
            return await super().post(*_args, **kwargs)

    client = _RecordingClient([_FakeAsrResponse(200, payload={"text": "hello there"})])
    monkeypatch.setattr(
        "fish_audio_suite_voice.asr.transcribe.httpx.AsyncClient", lambda **_kwargs: client
    )
    heard = asyncio.run(
        fish_asr(
            b"wav",
            "key",
            base="https://api.fish.audio",
            language='en\r\nContent-Disposition: form-data; name="hack"',
        )
    )
    assert heard == "hello there"
    assert seen["data"] == {"language": "en"}


def test_asr_connect_timeout_is_shorter_than_read(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class _RecordingClient(_FakeAsrClient):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__([_FakeAsrResponse(200, payload={"text": "hi"})])
            seen.update(kwargs)

    monkeypatch.setattr("fish_audio_suite_voice.asr.transcribe.httpx.AsyncClient", _RecordingClient)
    assert asyncio.run(fish_asr(b"wav", "key", base="https://api.fish.audio")) == "hi"
    timeout = seen["timeout"]
    assert isinstance(timeout, httpx.Timeout)
    assert timeout.connect == 10.0
    assert timeout.read == 60.0


def _install_asr(
    monkeypatch: pytest.MonkeyPatch,
    outcomes: list[_FakeAsrResponse | Exception],
) -> _FakeAsrClient:
    client = _FakeAsrClient(outcomes)
    monkeypatch.setattr(
        "fish_audio_suite_voice.asr.transcribe.httpx.AsyncClient",
        lambda **_kwargs: client,
    )
    return client


def _run_asr(
    monkeypatch: pytest.MonkeyPatch,
    outcomes: list[_FakeAsrResponse | Exception],
) -> tuple[str, _FakeAsrClient]:
    client = _install_asr(monkeypatch, outcomes)
    text = asyncio.run(fish_asr(b"wav", "key", base="https://api.fish.audio"))
    return text, client


def test_fish_asr_blank_text_keeps_segments(monkeypatch: pytest.MonkeyPatch) -> None:
    text, client = _run_asr(
        monkeypatch,
        [
            _FakeAsrResponse(
                200,
                payload={
                    "text": "",
                    "segments": [
                        {"text": "hello", "start": 0, "end": 0.4},
                        {"text": "there", "start": 0.4, "end": 1},
                    ],
                },
            )
        ],
    )
    assert text == "hello there"
    assert client.posts == 1


def test_fish_asr_watermark_keeps_real_segments(monkeypatch: pytest.MonkeyPatch) -> None:
    text, client = _run_asr(
        monkeypatch,
        [
            _FakeAsrResponse(
                200,
                payload={
                    "text": "Thanks for watching.",
                    "segments": [
                        {"text": "hello", "start": 0, "end": 0.4},
                        {"text": "there", "start": 0.4, "end": 1},
                    ],
                },
            )
        ],
    )
    assert text == "hello there"
    assert client.posts == 1


def test_fish_asr_drops_a_watermark_segment_beside_real_speech(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text, client = _run_asr(
        monkeypatch,
        [
            _FakeAsrResponse(
                200,
                payload={
                    "text": "Thanks for watching.",
                    "segments": [
                        {"text": "Thanks for watching.", "start": 0, "end": 0.4},
                        {"text": "ok", "start": 0.4, "end": 0.6},
                        {"text": "hello there friend", "start": 0.6, "end": 1.4},
                    ],
                },
            )
        ],
    )
    assert text == "ok hello there friend"
    assert "watching" not in text
    assert client.posts == 1


def test_fish_asr_drops_a_watermark_glued_to_real_speech(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text, client = _run_asr(
        monkeypatch,
        [
            _FakeAsrResponse(
                200,
                payload={
                    "text": "hello there friend. Thanks for watching.",
                    "segments": [
                        {"text": "hello there friend.", "start": 0, "end": 1.2},
                        {"text": "Thanks for watching.", "start": 1.2, "end": 2.0},
                    ],
                },
            )
        ],
    )
    assert text == "hello there friend."
    assert "watching" not in text
    assert client.posts == 1


def test_asr_retry_does_not_post_again_after_quit(monkeypatch: pytest.MonkeyPatch) -> None:
    stop = threading.Event()

    async def fake_sleep(_seconds: float) -> None:
        stop.set()

    monkeypatch.setattr("fish_audio_suite_voice.session.pause.asyncio.sleep", fake_sleep)
    client = _install_asr(
        monkeypatch,
        [
            _FakeAsrResponse(429, text='{"message": "slow down", "status": 429}'),
            _FakeAsrResponse(200, payload={"text": "should not run"}),
        ],
    )
    heard = asyncio.run(fish_asr(b"wav", "key", base="https://api.fish.audio", cancel=stop))
    assert heard == ""
    assert client.posts == 1


def test_asr_that_was_cancelled_before_the_call_never_posts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stop = threading.Event()
    stop.set()
    client = _install_asr(monkeypatch, [_FakeAsrResponse(200, payload={"text": "no"})])
    heard = asyncio.run(fish_asr(b"wav", "key", base="https://api.fish.audio", cancel=stop))
    assert heard == ""
    assert client.posts == 0


def test_asr_429_waits_at_least_retry_after(monkeypatch: pytest.MonkeyPatch) -> None:
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr("fish_audio_suite_voice.session.pause.asyncio.sleep", fake_sleep)
    slow = _FakeAsrResponse(429, text='{"message": "slow down", "status": 429}')
    slow.headers = {"retry-after": "3"}
    _install_asr(monkeypatch, [slow, _FakeAsrResponse(200, payload={"text": "hello there"})])
    heard = asyncio.run(fish_asr(b"wav", "key", base="https://api.fish.audio"))
    assert heard == "hello there"
    assert sum(slept) >= 3.0


@pytest.mark.parametrize("hint", ["-5", "nan", "inf", "1e9", "soon", "999999"])
def test_asr_ignores_an_unusable_retry_after(monkeypatch: pytest.MonkeyPatch, hint: str) -> None:
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr("fish_audio_suite_voice.session.pause.asyncio.sleep", fake_sleep)
    slow = _FakeAsrResponse(429, text='{"message": "slow down", "status": 429}')
    slow.headers = {"retry-after": hint}
    _install_asr(monkeypatch, [slow, _FakeAsrResponse(200, payload={"text": "hello there"})])
    assert asyncio.run(fish_asr(b"wav", "key", base="https://api.fish.audio")) == "hello there"
    # Only the ordinary jittered backoff is waited, never the bad hint.
    assert 0 < sum(slept) <= 3.0


def test_asr_uses_the_session_client_and_leaves_it_open() -> None:
    posts: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        posts.append(request)
        return httpx.Response(200, json={"text": "hello there"})

    async def run() -> tuple[str, bool]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            heard = await fish_asr(b"wav", "key", base="https://api.fish.audio", client=client)
            return heard, client.is_closed

    heard, closed = asyncio.run(run())
    assert heard == "hello there"
    assert closed is False
    assert len(posts) == 1


def test_fish_asr_retries_429_then_ok(monkeypatch: pytest.MonkeyPatch, sleeps: AsyncMock) -> None:
    text, client = _run_asr(
        monkeypatch,
        [
            _FakeAsrResponse(429, text='{"message": "slow down", "status": 429}'),
            _FakeAsrResponse(200, payload={"text": "hello there"}),
        ],
    )
    assert text == "hello there"
    assert client.posts == 2
    assert sleeps.await_count >= 1


def test_fish_asr_does_not_retry_401(monkeypatch: pytest.MonkeyPatch, sleeps: AsyncMock) -> None:
    client = _install_asr(
        monkeypatch,
        [_FakeAsrResponse(401, text='{"message": "Invalid Token", "status": 401}')],
    )
    with pytest.raises(FishHttpError) as exc:
        asyncio.run(fish_asr(b"wav", "key", base="https://api.fish.audio"))
    assert exc.value.status == 401
    assert client.posts == 1
    sleeps.assert_not_awaited()


def test_fish_asr_non_string_text_is_502(
    monkeypatch: pytest.MonkeyPatch, sleeps: AsyncMock
) -> None:
    client = _install_asr(monkeypatch, [_FakeAsrResponse(200, payload={"text": ["hello"]})])
    with pytest.raises(FishHttpError) as exc:
        asyncio.run(fish_asr(b"wav", "key", base="https://api.fish.audio"))
    assert exc.value.status == 502
    assert exc.value.message == "Fish returned a non-object body"
    assert client.posts == 1
    sleeps.assert_not_awaited()


def test_fish_asr_non_object_body_is_502(
    monkeypatch: pytest.MonkeyPatch, sleeps: AsyncMock
) -> None:
    client = _install_asr(monkeypatch, [_FakeAsrResponse(200, payload=["hello"])])
    with pytest.raises(FishHttpError) as exc:
        asyncio.run(fish_asr(b"wav", "key", base="https://api.fish.audio"))
    assert exc.value.status == 502
    assert exc.value.message == "Fish returned a non-object body"
    assert client.posts == 1
    sleeps.assert_not_awaited()


def test_fish_asr_non_json_body_is_502(monkeypatch: pytest.MonkeyPatch, sleeps: AsyncMock) -> None:
    class _Broken(_FakeAsrResponse):
        def json(self) -> dict[str, Any]:
            raise json.JSONDecodeError("Expecting value", "", 0)

    client = _install_asr(monkeypatch, [_Broken(200)])
    with pytest.raises(FishHttpError) as exc:
        asyncio.run(fish_asr(b"wav", "key", base="https://api.fish.audio"))
    assert exc.value.status == 502
    assert exc.value.message == "Fish returned a non-JSON body"
    assert client.posts == 1
    sleeps.assert_not_awaited()

    class _NotUtf8(_FakeAsrResponse):
        def json(self) -> dict[str, Any]:
            raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")

    client = _install_asr(monkeypatch, [_NotUtf8(200)])
    with pytest.raises(FishHttpError) as exc:
        asyncio.run(fish_asr(b"wav", "key", base="https://api.fish.audio"))
    assert exc.value.status == 502
    assert exc.value.message == "Fish returned a non-JSON body"


def test_fish_asr_retries_timeout_then_ok(
    monkeypatch: pytest.MonkeyPatch, sleeps: AsyncMock
) -> None:
    text, client = _run_asr(
        monkeypatch,
        [
            httpx.TimeoutException("timed out"),
            _FakeAsrResponse(200, payload={"text": "hello there"}),
        ],
    )
    assert text == "hello there"
    assert client.posts == 2
    assert sleeps.await_count >= 1


def test_asr_sends_the_chosen_model_and_strips_cues(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class _RecordingClient(_FakeAsrClient):
        async def post(self, *_args: object, **kwargs: object) -> _FakeAsrResponse:
            seen.update(kwargs)
            return await super().post(*_args, **kwargs)

    payload = {"text": "<|speaker:0|> open the door [laughter] please"}
    client = _RecordingClient([_FakeAsrResponse(200, payload=payload)])
    monkeypatch.setattr(
        "fish_audio_suite_voice.asr.transcribe.httpx.AsyncClient", lambda **_kwargs: client
    )
    heard = asyncio.run(
        fish_asr(b"wav", "key", base="https://api.fish.audio", model="transcribe-1-pro")
    )
    assert seen["headers"]["model"] == "transcribe-1-pro"
    assert heard == "open the door please"


_PRO_BODY: dict[str, Any] = {
    "text": "<|speaker:0|> 你好。 <|speaker:1|> [高兴]很开心认识你。 <|speaker:0|> 我也是。",
    "duration": 6.4,
    "segments": [
        {"text": "你", "start": 0.32, "end": 0.56},
        {"text": "好", "start": 0.56, "end": 0.88},
    ],
    "speaker_turns": [
        {"speaker": "speaker:0", "text": "你好。", "start": 0.32, "end": 0.88},
        {"speaker": "speaker:1", "text": "[高兴]很开心认识你。", "start": 1.84, "end": 3.2},
        {"speaker": "speaker:0", "text": "我也是。", "start": 4.56, "end": 5.36},
    ],
    "language_code": "zh",
    "language": "Chinese",
    "request_id": "0b6f4c1e",
}


def test_default_model_is_pro_and_its_markers_never_reach_the_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    class _RecordingClient(_FakeAsrClient):
        async def post(self, *_args: object, **kwargs: object) -> _FakeAsrResponse:
            seen.update(kwargs)
            return await super().post(*_args, **kwargs)

    client = _RecordingClient([_FakeAsrResponse(200, payload=_PRO_BODY)])
    monkeypatch.setattr(
        "fish_audio_suite_voice.asr.transcribe.httpx.AsyncClient", lambda **_kwargs: client
    )
    heard = asyncio.run(fish_asr(b"wav", "key", base="https://api.fish.audio"))
    assert seen["headers"]["model"] == "transcribe-2-pro"
    # What fish_asr returns is the user line the LLM gets: no speaker marker, no cue.
    assert heard == "你好。 很开心认识你。 我也是。"
    assert "<|" not in heard
    assert "[" not in heard


@pytest.mark.parametrize(
    ("hint", "model", "sent"),
    [
        ("en-US", "", {"language": "en"}),
        ("EN", "", {"language": "en"}),
        ("zh_CN", "", {"language": "zh"}),
        ("English", "", {"language": "english"}),
        ("yue", "", {"language": "yue"}),
        ("", "", None),
        ("English", "transcribe-1-pro", None),
        ("yue", "transcribe-1-pro", None),
        ("en-US", "transcribe-1-pro", {"language": "en"}),
    ],
)
def test_asr_language_is_reduced_to_a_hint_the_model_takes(
    monkeypatch: pytest.MonkeyPatch, hint: str, model: str, sent: dict[str, str] | None
) -> None:
    seen: dict[str, Any] = {}

    class _RecordingClient(_FakeAsrClient):
        async def post(self, *_args: object, **kwargs: object) -> _FakeAsrResponse:
            seen.update(kwargs)
            return await super().post(*_args, **kwargs)

    client = _RecordingClient([_FakeAsrResponse(200, payload={"text": "hello there"})])
    monkeypatch.setattr(
        "fish_audio_suite_voice.asr.transcribe.httpx.AsyncClient", lambda **_kwargs: client
    )
    asyncio.run(
        fish_asr(b"wav", "key", base="https://api.fish.audio", language=hint, model=model)
    )
    assert seen["data"] == sent


def test_asr_error_names_the_fish_request_id(monkeypatch: pytest.MonkeyPatch) -> None:
    from_header = _FakeAsrResponse(
        400, text='{"message": "invalid audio", "code": "invalid_audio"}'
    )
    from_header.headers = {"x-request-id": "req-head"}
    _install_asr(monkeypatch, [from_header])
    with pytest.raises(FishHttpError) as caught:
        asyncio.run(fish_asr(b"wav", "key", base="https://api.fish.audio"))
    assert caught.value.message == "invalid audio (request_id req-head)"

    from_body = _FakeAsrResponse(
        400, text='{"status": 400, "message": "too long", "request_id": "req-body"}'
    )
    _install_asr(monkeypatch, [from_body])
    with pytest.raises(FishHttpError) as caught:
        asyncio.run(fish_asr(b"wav", "key", base="https://api.fish.audio"))
    assert caught.value.message == "too long (request_id req-body)"

    _install_asr(monkeypatch, [_FakeAsrResponse(400, text="plain failure")])
    with pytest.raises(FishHttpError) as caught:
        asyncio.run(fish_asr(b"wav", "key", base="https://api.fish.audio"))
    assert caught.value.message == "plain failure"


def test_asr_done_debug_line_names_the_fish_request_id(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    reply = _FakeAsrResponse(200, payload={"text": "hello there"})
    reply.headers = {"x-request-id": "req-ok"}
    _install_asr(monkeypatch, [reply])
    configure_voice_logging(debug=1)
    try:
        assert asyncio.run(fish_asr(b"wav", "key", base="https://api.fish.audio")) == "hello there"
        done = [line for line in capsys.readouterr().err.splitlines() if "status=200" in line]
    finally:
        configure_voice_logging(debug=False)
    assert len(done) == 1
    assert "done" in done[0]
    assert done[0].endswith("request_id=req-ok")


_TONE_BODY: dict[str, Any] = {
    "text": "[laughter] Oh that is great. [tired] Really.",
    "segments": [],
}


def _tone_client(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _FakeAsrClient([_FakeAsrResponse(200, payload=_TONE_BODY)])
    monkeypatch.setattr(
        "fish_audio_suite_voice.asr.transcribe.httpx.AsyncClient", lambda **_kwargs: client
    )


def test_tone_is_kept_beside_the_unchanged_text_when_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    _tone_client(monkeypatch)
    got = asyncio.run(fish_asr_result(b"wav", "key", base="https://api.fish.audio", hear_tone=True))
    assert got == AsrResult("Oh that is great. Really.", ("laughter", "tired"))


def test_tone_is_not_returned_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    _tone_client(monkeypatch)
    got = asyncio.run(fish_asr_result(b"wav", "key", base="https://api.fish.audio"))
    assert got == AsrResult("Oh that is great. Really.")


def test_fish_asr_never_answers_what_is_left_of_a_hallucination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Cutting the watermark segment out of "Like and subscribe." used to leave "Like and",
    # which the loop answered. The whole line is the hallucination, so it is kept whole and
    # the hearing gate drops it.
    text, _client = _run_asr(
        monkeypatch,
        [
            _FakeAsrResponse(
                200,
                payload={"text": "Like and subscribe.", "segments": [{"text": "Subscribe."}]},
            )
        ],
    )
    assert text == "Like and subscribe."
