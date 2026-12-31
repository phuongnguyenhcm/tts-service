import sys
from types import SimpleNamespace
import pytest

from app.core import InvalidOptionsError, SynthesisOptions
from app.engines.edge_engine import EdgeTTSEngine


@pytest.fixture
def capture_communicate(monkeypatch):
    captured: dict[str, object] = {}

    class StubCommunicate:
        def __init__(self, *, text, voice, rate, volume, pitch):
            captured.update(
                text=text,
                voice=voice,
                rate=rate,
                volume=volume,
                pitch=pitch,
            )

        async def stream(self):
            yield {"type": "WordBoundary", "data": b"ignored"}
            yield {"type": "audio", "data": b"mp3-part-1"}
            yield {"type": "audio", "data": b""}
            yield {"type": "audio", "data": b"mp3-part-2"}

    monkeypatch.setitem(
        sys.modules, "edge_tts", SimpleNamespace(Communicate=StubCommunicate)
    )
    return captured


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("typed_voice", "extra", "expected_voice"),
    [
        ("vi-VN-NamMinhNeural", {}, "vi-VN-NamMinhNeural"),
        (None, {"voice": "vi-VN-NamMinhNeural"}, "vi-VN-NamMinhNeural"),
        (
            "vi-VN-HoaiMyNeural",
            {"voice": "vi-VN-NamMinhNeural"},
            "vi-VN-HoaiMyNeural",
        ),
        ("  vi-VN-NamMinhNeural  ", {}, "vi-VN-NamMinhNeural"),
        (None, {}, "vi-VN-HoaiMyNeural"),
        (None, {"voice": None}, "vi-VN-HoaiMyNeural"),
    ],
)
async def test_edge_voice_precedence(
    capture_communicate, typed_voice, extra, expected_voice
):
    engine = EdgeTTSEngine(voice="vi-VN-HoaiMyNeural")
    options = SynthesisOptions(voice=typed_voice, extra=extra)

    audio = await engine.synthesize("Xin chào", options)

    assert audio.data == b"mp3-part-1mp3-part-2"
    assert audio.format == "mp3"
    assert audio.mime_type == "audio/mpeg"
    assert capture_communicate["voice"] == expected_voice


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options",
    [
        SynthesisOptions(voice="   "),
        SynthesisOptions(voice="", extra={"voice": "vi-VN-NamMinhNeural"}),
        SynthesisOptions(extra={"voice": 123}),
        SynthesisOptions(extra={"rate": "-100%"}),
        SynthesisOptions(speed=float("nan")),
    ],
)
async def test_edge_rejects_invalid_options(capture_communicate, options):
    engine = EdgeTTSEngine(voice="vi-VN-HoaiMyNeural")

    with pytest.raises(InvalidOptionsError):
        [chunk async for chunk in engine.iter_audio("Xin chào", options)]