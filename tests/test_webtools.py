"""Web access: public-only fetching, page text, search parsing and the model-driven lookup loop."""
import asyncio
import json
import httpx
from monas import webtools as wt


def run(c):
    return asyncio.run(c)


def test_private_and_odd_addresses_are_refused():
    for u in ("http://localhost/x", "http://127.0.0.1/", "http://192.168.1.5/", "http://10.0.0.2/", "http://100.64.0.1:47832/v1",
              "http://m2.tail1234.ts.net/", "http://printer.local/", "file:///etc/passwd", "http://u:p@example.com/", "http://example.com:8080/",
              "http://169.254.169.254/latest/meta-data/", "http://[::1]/"):
        try:
            run(wt.check_url(u))
        except wt.WebError:
            continue
        raise AssertionError(u)


def test_page_text_drops_scripts_and_keeps_words():
    t, x = wt.page_text("<html><head><title>Hi  there</title></head><body><nav>menu</nav><script>evil()</script><h1>Head</h1><p>Some <b>bold</b> text</p></body></html>")
    assert t == "Hi there" and "Some bold text" in x and "evil" not in x and "menu" not in x


def test_ddg_results_parse_with_redirect_links():
    mk = ('<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fa&rut=x">Example <b>A</b></a>'
          '<a class="result__snippet" href="#">About <b>a</b> thing</a>'
          '<a class="result__a" href="https://example.net/b">Second</a><a class="result__snippet" href="#">Other</a>')
    r = wt.parse_ddg(mk)
    assert r[0] == {"title": "Example A", "url": "https://example.org/a", "snippet": "About a thing"} and r[1]["url"] == "https://example.net/b"


class Fake:
    def __init__(self, calls):
        self.calls, self.seen = calls, []

    async def complete(self, req):
        self.seen.append(req)
        from monas.upstream import Completion
        return Completion(tool_calls=self.calls.pop(0)) if self.calls else Completion(content="done")


def test_gather_runs_the_models_lookups_and_adds_findings_to_the_last_user_message(monkeypatch):
    async def fake_search(client, q, searx="", n=6):
        return [{"title": "Result", "url": "https://example.org/r", "snippet": "snip"}]
    monkeypatch.setattr(wt, "search", fake_search)
    call = [{"id": "1", "type": "function", "function": {"name": "web_search", "arguments": json.dumps({"query": "honda fit recall"})}}]
    f = Fake([call])
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "any recall on my k4?"}]
    steps, out = run(wt.gather(f, msgs, "", httpx.AsyncClient()))
    assert steps == [{"tool": "search", "text": "honda fit recall", "r": [{"t": "Result", "u": "https://example.org/r"}]}]
    assert out[0] == msgs[0] and out[-1]["content"].startswith("any recall on my k4?") and "https://example.org/r" in out[-1]["content"]
    assert msgs[-1]["content"] == "any recall on my k4?"                      # the original is untouched
    assert f.seen[0]["tools"] and "web_search" in json.dumps(f.seen[0]["tools"]) and f.seen[0]["max_tokens"] == 500


def _one_result(monkeypatch, seen=None):
    async def fake_search(client, q, searx="", n=6):
        if seen is not None:
            seen.append(q)
        return [{"title": "Result", "url": "https://example.org/r", "snippet": "snip"}]
    monkeypatch.setattr(wt, "search", fake_search)


def test_model_that_makes_no_tool_call_still_gets_the_question_searched(monkeypatch):
    seen = []
    _one_result(monkeypatch, seen)
    msgs = [{"role": "user", "content": "what is the weather in Springfield today"}]
    steps, out = run(wt.gather(Fake([]), msgs, "", httpx.AsyncClient()))
    assert seen == ["what is the weather in Springfield today"]
    assert steps and steps[0]["tool"] == "search" and "https://example.org/r" in out[-1]["content"]


def test_model_that_answers_search_in_words_is_understood(monkeypatch):
    seen = []
    _one_result(monkeypatch, seen)

    class Words(Fake):
        async def complete(self, req):
            from monas.upstream import Completion
            return Completion(content="SEARCH: honda fit sport price")
    steps, out = run(wt.gather(Words([]), [{"role": "user", "content": "how much is the k4"}], "", httpx.AsyncClient()))
    assert seen == ["honda fit sport price"] and "https://example.org/r" in out[-1]["content"]


def test_model_that_rejects_tools_falls_back_to_searching_the_question(monkeypatch):
    seen = []
    _one_result(monkeypatch, seen)

    class Refuses(Fake):
        async def complete(self, req):
            raise RuntimeError("tools not supported")
    steps, out = run(wt.gather(Refuses([]), [{"role": "user", "content": "latest news on the k4"}], "", httpx.AsyncClient()))
    assert seen == ["latest news on the k4"] and "https://example.org/r" in out[-1]["content"]


def test_failed_search_tells_the_model_it_failed_not_that_it_has_no_web(monkeypatch):
    async def broken(client, q, searx="", n=6):
        raise wt.WebError("search answered 403")
    monkeypatch.setattr(wt, "search", broken)
    msgs = [{"role": "user", "content": "latest news on the k4"}]
    steps, out = run(wt.gather(Fake([]), msgs, "", httpx.AsyncClient()))
    note = out[-1]["content"]
    assert "did not work" in note and "403" in note and "Do not say you are unable" in note
    assert steps and steps[0]["tool"] == "failed"
    assert msgs[-1]["content"] == "latest news on the k4"


def test_lite_search_page_parses():
    page = ("<table><tr><td><a rel=\"nofollow\" href=\"//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fa&rut=x\" class='result-link'>Example A</a></td></tr>"
            "<tr><td class='result-snippet'>About <b>A</b> here</td></tr>"
            "<tr><td><a rel=\"nofollow\" href=\"//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fb\" class='result-link'>Example B</a></td></tr></table>")
    rows = wt.parse_ddg_lite(page)
    assert [r["url"] for r in rows] == ["https://example.org/a", "https://example.org/b"]
    assert rows[0]["title"] == "Example A" and rows[0]["snippet"] == "About A here"


def test_open_page_refusal_is_reported_not_raised():
    text, label = run(wt.run_tool(httpx.AsyncClient(), "open_page", {"url": "http://192.168.0.1/"}, ""))
    assert text.startswith("Could not do that") and label["tool"] == "failed"


def test_auto_precheck_picks_web_questions_and_skips_the_rest():
    yes = ["What's the latest on the Honda Fit recall?", "how much is a Tesla Model 3 right now", "Summarize https://example.org/post",
           "who won the game last night", "best phone releases in 2026", "is the DMV still open on Saturdays"]
    no = ["Write a haiku about autumn leaves", "explain how a mutex works", "fix this python function please", "hi", "translate good morning to Russian"]
    assert all(wt.needs_web(t) for t in yes), [t for t in yes if not wt.needs_web(t)]
    assert not any(wt.needs_web(t) for t in no), [t for t in no if wt.needs_web(t)]


def test_text_plan_edge_cases():
    assert wt._parse_text_plan("NONE") == []
    assert wt._parse_text_plan("SEARCH: none") == []
    many = "\n".join(f"SEARCH: q{i}" for i in range(10))
    assert len(wt._parse_text_plan(many)) == wt.MAX_CALLS_PER_STEP
    assert wt._parse_text_plan("sure!\nsearch = honda fit price") == ["honda fit price"]


def test_stray_search_line_after_real_tool_calls_is_ignored(monkeypatch):
    seen = []
    _one_result(monkeypatch, seen)

    class Two(Fake):
        n = 0
        async def complete(self, req):
            from monas.upstream import Completion
            Two.n += 1
            if Two.n == 1:
                return Completion(content="", tool_calls=[{"id": "1", "function": {"name": "web_search", "arguments": '{"query": "first"}'}}])
            return Completion(content="SEARCH: should not run")
    run(wt.gather(Two([]), [{"role": "user", "content": "hi"}], "", httpx.AsyncClient()))
    assert seen == ["first"]


def test_owned_client_is_closed_even_when_cancelled(monkeypatch):
    closed = []

    class C:
        async def aclose(self):
            closed.append(1)
    monkeypatch.setattr(wt.httpx, "AsyncClient", lambda *a, **k: C())

    class Boom(Fake):
        async def complete(self, req):
            raise asyncio.CancelledError()
    try:
        run(wt.gather(Boom([]), [{"role": "user", "content": "x"}], "", None))
    except BaseException:
        pass
    assert closed
