import time

from monas import eta as E


def timings(pt=1000, ptps=500.0, ttft=2.5, ct=200, gtps=40.0):
    return {"prompt_tokens": pt, "prompt_tps": ptps, "ttft_ms": ttft * 1000, "completion_tokens": ct, "gen_tps": gtps}


def model(tmp_path):
    return E.EtaModel(tmp_path / "eta.json")


def test_nothing_learned_means_no_estimate(tmp_path):
    assert model(tmp_path).predict("pc", "qwen", 500) is None


def test_prediction_scales_with_prompt_size_and_uses_typical_length_and_speed(tmp_path):
    m = model(tmp_path); t = time.time()
    for i in range(6):
        m.add("pc", "qwen", timings(), now=t - 600 + i * 30)
    small = m.predict("pc", "qwen", 500, now=t)
    big = m.predict("pc", "qwen", 5000, now=t)
    assert small["tok"] == 200 and small["tps"] == 40.0 and small["n"] == 6 and not small["cold"]
    assert big["ttft"] > small["ttft"] * 3                     # ten times the prompt takes much longer to read
    assert abs(small["ttft"] - (500 / 500 + 0.5)) < 0.01       # 1 s reading + the usual 0.5 s overhead


def test_thinking_replies_are_longer_and_are_predicted_separately(tmp_path):
    m = model(tmp_path); t = time.time()
    for i in range(4):
        m.add("pc", "qwen", timings(ct=150), thinking=False, now=t - 400 + i * 30)
        m.add("pc", "qwen", timings(ct=900), thinking=True, now=t - 395 + i * 30)
    assert m.predict("pc", "qwen", 500, thinking=False, now=t)["tok"] == 150
    assert m.predict("pc", "qwen", 500, thinking=True, now=t)["tok"] == 900


def test_a_model_that_needed_loading_adds_the_load_time_after_it_has_been_idle(tmp_path):
    m = model(tmp_path); t = time.time()
    for i in range(5):
        m.add("pc", "qwen", timings(ttft=2.5), now=t - 7200 + i * 20)          # warm
    m.add("pc", "qwen", timings(ttft=40.0), now=t - 3000)                       # came back after ~50 min idle: 40 s first word (a load)
    for i in range(3):
        m.add("pc", "qwen", timings(ttft=2.5), now=t - 2900 + i * 20)
    warm = m.predict("pc", "qwen", 1000, now=t - 2840 + 30)
    after_idle = m.predict("pc", "qwen", 1000, now=t + 4000)
    assert not warm["cold"] and after_idle["cold"] and after_idle["ttft"] > warm["ttft"] + 20


def test_short_or_broken_replies_are_ignored_and_the_file_survives_restarts(tmp_path):
    m = model(tmp_path)
    m.add("pc", "qwen", timings(ct=2)); m.add("pc", "qwen", {"ttft_ms": None}); m.add("pc", "qwen", {})
    assert m.data == {}
    m.add("pc", "qwen", timings())
    assert E.EtaModel(tmp_path / "eta.json").predict("pc", "qwen", 100)["n"] == 1
    (tmp_path / "eta.json").write_text("{not json")
    assert E.EtaModel(tmp_path / "eta.json").data == {}                          # a damaged file just means starting over


def test_only_numbers_are_stored(tmp_path):
    m = model(tmp_path)
    m.add("pc", "qwen", {**timings(), "secret": "hello there"})
    assert "hello there" not in (tmp_path / "eta.json").read_text()


def test_prompt_size_estimate_counts_text_and_images():
    msgs = [{"role": "user", "content": "x" * 3600}, {"role": "user", "content": [{"type": "text", "text": "y" * 360}, {"type": "image_url", "image_url": {"url": "data:"}}]}]
    assert 1900 < E.prompt_tokens_estimate(msgs) < 2100
