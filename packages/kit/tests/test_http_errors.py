from __future__ import annotations

import json
import random

import pytest

from fish_audio_suite_kit import (
    FishErrorBody,
    FishHttpError,
    bearer,
    fish_backoff_s,
    fish_request_id,
    parse_asr_body,
    parse_fish_error,
    should_retry_fish_status,
)
from fish_audio_suite_kit.http.http_errors import (
    FISH_BACKOFF_CAP_S,
    FISH_RETRY_AFTER_CAP_S,
)


def test_fish_error_message_is_utf8() -> None:
    body = FishErrorBody.of(502, "bad \ud800 byte")
    assert "\ud800" not in body.message
    body.message.encode("utf-8")
    err = FishHttpError(502, "bad \ud800 byte")
    err.message.encode("utf-8")


def test_fish_error_ignores_a_body_status_that_is_not_an_error() -> None:
    success = parse_fish_error(500, {"message": "nope", "status": 200})
    assert success.status == 500
    assert success.message == "nope"
    assert parse_fish_error(429, {"message": "slow", "status": 0}).status == 429
    assert parse_fish_error(500, {"message": "nope", "status": 402}).status == 402


def test_fish_validation_array_uses_the_field_messages() -> None:
    body = [
        {"loc": ["body", "text"], "msg": "Field required"},
        {"loc": ["body", "format"], "msg": "unexpected format"},
    ]
    assert parse_fish_error(422, body).message == "Field required; unexpected format"
    mixed = [
        {"loc": ["body", "text"], "msg": "Field required"},
        {"loc": ["body", "format"]},
        "nope",
    ]
    assert parse_fish_error(422, mixed).message == "Field required"
    encoded = parse_fish_error(422, json.dumps(body).encode())
    assert encoded.status == 422
    assert encoded.message == "Field required; unexpected format"
    assert parse_fish_error(422, b"[1, 2]").message == "[1, 2]"
    wrapped = {"detail": [{"loc": ["body", "input"], "msg": "field required", "type": "missing"}]}
    assert parse_fish_error(422, wrapped).message == "field required"
    named = {"detail": [{"loc": ["body", "voice"], "message": "field required"}]}
    assert parse_fish_error(422, named).message == "field required"
    assert parse_fish_error(400, {"message": ["bad voice", "too long"]}).message == (
        "bad voice; too long"
    )


def test_fish_field_errors_name_each_field() -> None:
    body = {
        "status": 422,
        "message": "Invalid request",
        "errors": [
            {"field": "page_size", "in": "query", "code": "too_small", "message": "Must be >= 1"},
            {"field": "", "in": "body", "code": "missing", "message": "text is required"},
            {"field": "voice", "message": ""},
            "nope",
        ],
    }
    assert parse_fish_error(422, body).message == (
        "Invalid request (page_size: Must be >= 1; text is required)"
    )
    only = {"status": 422, "errors": [{"field": "speed", "message": "Must be <= 2"}]}
    assert parse_fish_error(422, only).message == "speed: Must be <= 2"
    plain: dict[str, object] = {"status": 422, "message": "Phone call refused", "errors": []}
    assert parse_fish_error(422, plain).message == "Phone call refused"


def test_one_validation_object_uses_the_field_message() -> None:
    body = {"detail": {"loc": ["body", "input"], "msg": "field required", "type": "missing"}}
    assert parse_fish_error(422, body).message == "field required"
    hidden = {"message": {"message": None}, "detail": {"msg": "bad voice"}}
    assert parse_fish_error(400, hidden).message == "bad voice"
    nested = {"message": {"message": [{"msg": "field required"}, {"msg": "bad format"}]}}
    assert parse_fish_error(422, nested).message == "field required; bad format"
    words = {"detail": {"message": ["bad voice", "too long"]}}
    assert parse_fish_error(400, words).message == "bad voice; too long"


def test_blank_fish_message_does_not_hide_detail() -> None:
    assert parse_fish_error(400, {"message": "", "detail": "voice not found"}).message == (
        "voice not found"
    )
    assert parse_fish_error(400, {"message": "  ", "detail": "voice not found"}).message == (
        "voice not found"
    )
    assert parse_fish_error(502, {"message": "", "error": {"message": "upstream"}}).message == (
        "upstream"
    )
    kept = parse_fish_error(400, {"message": "bad voice", "detail": "ignored"})
    assert kept.message == "bad voice"


def test_fish_error_falls_back_when_the_body_is_empty() -> None:
    assert parse_fish_error(500, "").message == "HTTP 500"
    assert parse_fish_error(500, None).message == "HTTP 500"
    assert parse_fish_error(500, b'{"message": "down"}').message == "down"
    assert parse_fish_error(500, {"message": {"message": None}}).message == "error"


def test_parse_asr_body_text_or_502() -> None:
    data, text = parse_asr_body({"text": "hello"})
    assert data.get("text") == "hello"
    assert text == "hello"
    assert parse_asr_body({})[1] == ""
    assert parse_asr_body({"text": None})[1] == ""
    with pytest.raises(FishHttpError) as missing:
        parse_asr_body(["hello"])
    assert missing.value.status == 502
    with pytest.raises(FishHttpError) as bad_text:
        parse_asr_body({"text": ["hello"]})
    assert bad_text.value.message == "Fish returned a non-object body"


def test_bearer_drops_a_key_that_would_split_the_header() -> None:
    assert bearer("sk-test") == "Bearer sk-test"
    assert bearer("  sk-test  ") == "Bearer sk-test"
    assert bearer("sk-test\r\nX-Injected: 1") == "Bearer "
    assert "\n" not in bearer("sk-test\nX-Injected: 1")
    assert bearer("sk-\ud800") == "Bearer "


def test_fish_error_shape_and_retry_policy() -> None:
    assert should_retry_fish_status(429)
    assert should_retry_fish_status(503)
    assert not should_retry_fish_status(400)
    assert not should_retry_fish_status(401)
    assert not should_retry_fish_status(402)
    assert not should_retry_fish_status(404)
    assert parse_fish_error(401, {"message": "Invalid Token", "status": 401}) == FishErrorBody(
        401, "Invalid Token"
    )
    assert parse_fish_error(400, b"not json").message == "not json"
    assert parse_fish_error(502, {"error": {"message": "upstream"}}).message == "upstream"


class _FixedRandom(random.Random):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def random(self) -> float:
        return self.value


@pytest.mark.parametrize(
    ("attempt", "draw", "expected"),
    [(0, 0.0, 0.5), (0, 1.0, 1.0), (3, 0.0, 4.0), (3, 1.0, 8.0), (20, 1.0, FISH_BACKOFF_CAP_S)],
)
def test_backoff_is_exponential_with_equal_jitter(
    attempt: int, draw: float, expected: float
) -> None:
    rng = _FixedRandom(draw)
    assert fish_backoff_s(attempt, rng=rng) == pytest.approx(expected)


def test_backoff_honors_retry_after_up_to_a_cap() -> None:
    rng = _FixedRandom(0.0)
    assert fish_backoff_s(0, retry_after=7, rng=rng) == 7
    assert fish_backoff_s(0, retry_after=10_000, rng=rng) == FISH_RETRY_AFTER_CAP_S
    assert fish_backoff_s(0, retry_after=-1, rng=rng) == 0.5
    assert fish_backoff_s(0, retry_after=float("nan"), rng=rng) == 0.5
    assert 0.5 <= fish_backoff_s(0) <= 1.0


def test_fish_http_error_factories_carry_the_documented_status_and_message() -> None:
    for built, status, message in (
        (FishHttpError.for_unreachable(), 502, "Fish upstream unreachable"),
        (FishHttpError.for_non_json(), 502, "Fish returned a non-JSON body"),
        (FishHttpError.for_non_object(), 502, "Fish returned a non-object body"),
    ):
        assert (built.status, built.message) == (status, message)
    timed_out = FishHttpError.for_timeout()
    assert (timed_out.status, timed_out.message) == (504, "Fish request timed out")


def test_a_deeply_nested_error_body_is_kept_as_text() -> None:
    body = "[" * 20_000
    parsed = parse_fish_error(502, body)
    assert parsed.status == 502
    assert parsed.message.startswith("[[[")


def test_fish_request_id_reads_the_body_or_the_header_and_keeps_one_short_line() -> None:
    body = {"request_id": "req-body", "status": 400}
    headers = {"x-request-id": "req-header"}
    assert fish_request_id(body, headers) == "req-body"
    assert fish_request_id(body, headers, header_first=True) == "req-header"
    assert fish_request_id({}, headers) == "req-header"
    assert fish_request_id(body, None, header_first=True) == "req-body"
    assert fish_request_id(["not", "an", "object"], {}) == ""
    assert fish_request_id({"request_id": True}, {}) == ""
    assert fish_request_id({"request_id": 42}, {}) == "42"
    assert fish_request_id({"request_id": " a\r\nX-Evil: 1"}, {}) == "a"
    assert fish_request_id({"request_id": "x\ty"}, {}) == "x"
    assert fish_request_id({"request_id": " \n "}, {"x-request-id": "h"}) == "h"
    assert fish_request_id({"request_id": "x" * 500}, {}) == "x" * 128


def test_a_fish_error_carries_its_code_and_request_id() -> None:
    body = b'{"message": "too long", "code": "audio_too_long", "request_id": "req-1"}'
    found = parse_fish_error(400, body, {"x-request-id": "hdr-1"})
    assert (found.message, found.code, found.request_id) == ("too long", "audio_too_long", "req-1")
    assert parse_fish_error(400, body, {"x-request-id": "hdr-1"}, header_first=True).request_id == (
        "hdr-1"
    )
    plain = parse_fish_error(502, b"bad gateway", {"x-request-id": " rid\nX: 1"})
    assert (plain.code, plain.request_id) == ("", "rid")
    assert parse_fish_error(400, {"code": True, "request_id": ["x"]}).code == ""


@pytest.mark.parametrize("depth", [1_000, 2_000])
def test_a_message_nested_too_deep_to_read_is_a_plain_error(depth: int) -> None:
    # The body parses, but reading "message" to the bottom raised RecursionError.
    body = '{"message":' * depth + '"x"' + "}" * depth
    found = parse_fish_error(502, body)
    assert (found.status, found.message) == (502, "error")


def test_an_error_body_with_a_number_too_long_to_parse_is_kept_as_text() -> None:
    body = b'{"status": ' + b"1" * 5000 + b"}"
    found = parse_fish_error(502, body)
    assert (found.status, found.message) == (502, body.decode())
