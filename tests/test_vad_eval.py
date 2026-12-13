import pytest

pytest.importorskip("espeakng_loader")


def test_vad_eval_finds_every_question_without_cutting_pauses():
    from app.config import Settings
    from app.vad import SileroVAD, find_silero_model
    from bench.eval_vad import QUESTIONS, build_track, espeak_clips, score

    s = Settings(_env_file=None)
    tr = build_track(espeak_clips(QUESTIONS[:4]))
    r = score(tr, tr.audio, SileroVAD(find_silero_model(s.silero_model_path)), s)
    assert r["turns_found"] == "4/4"
    assert r["cut_offs"] == 0  # a 200 ms thinking pause must not end the turn
    assert r["end_ms"] < 500
