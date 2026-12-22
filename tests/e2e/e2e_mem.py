"""Playwright flows for built-in memory: two phones, proposals, recall, auto-save on + undo, commands, delete, forget all,
export, chat search + jump, learn from past chats, starter badge. Screenshots go to /tmp/mem_*.png.
Run start_mem.sh first."""
import json as _j, pathlib as _p
SEEDN = len(_j.load(open(str(_p.Path(__file__).resolve().parents[2] / 'monas' / 'seed_memory.json'))))
import json, os, time
from playwright.sync_api import sync_playwright

URL, SEEDED = 'http://127.0.0.1:1290/', 'http://127.0.0.1:1291/'
CALLS = '/tmp/mem_calls.jsonl'
errs, fails = [], []


def ok(c, m):
    print(('PASS ' if c else 'FAIL ') + m)
    if not c: fails.append(m)


def calls(extractor=None):
    if not os.path.exists(CALLS): return []
    rows = [json.loads(l) for l in open(CALLS) if l.strip()]
    return rows if extractor is None else [r for r in rows if r['extractor'] == extractor]


def rules(*r): json.dump(list(r), open('/tmp/mem_extract.json', 'w'))


def add_fact(text, kind='fact', topic='general'): return json.dumps({"add": [{"text": text, "kind": kind, "topic": topic}], "forget": []})


with sync_playwright() as pw:
    br = pw.chromium.launch()

    def mk(url=URL, **kw):
        o = dict(viewport={'width': 390, 'height': 820}, has_touch=True, is_mobile=True); o.update(kw)
        c = br.new_context(**o); p = c.new_page()
        p.on('pageerror', lambda e: errs.append(str(e))); p.on('console', lambda m: errs.append(m.text) if m.type == 'error' else None)
        p.goto(url); p.wait_for_function("S.live===true", timeout=10000); p.wait_for_function("MEM.ok!==null", timeout=8000); return c, p

    def send(p, text):
        n = p.evaluate("document.querySelectorAll('#thread .msg.assistant').length")
        p.fill('#input', text); p.click('#send')
        p.wait_for_function(f"document.querySelectorAll('#thread .msg.assistant').length>{n}", timeout=8000)
        p.wait_for_function("!document.querySelector('#thread .msg.assistant:last-child.live') && document.querySelector('#thread .msg.assistant:last-child .body').innerText.trim().length>0", timeout=10000)
        time.sleep(0.3)

    api = lambda p, path, method='GET', body=None: p.evaluate("([path,method,body])=>fetch(path,{method,headers:{'content-type':'application/json'},body:body?JSON.stringify(body):undefined}).then(r=>r.json().catch(()=>({})))", [path, method, body])

    A_ctx, A = mk(); B_ctx, B = mk()
    ok(A.evaluate("MEM.ok") is True, 'memory present on this hub')
    api(A, '/api/memory/settings', 'PUT', {'auto_save': 'ask'})

    # ---- 1. ask mode: proposal chip on both phones, Keep, shows in the other phone's Memory list
    rules({"if": "oolong", "answer": add_fact("Prefers oolong tea in the evening", "preference", "drinks")})
    send(A, "I always prefer oolong tea in the evening")
    A.wait_for_selector('.memchip.prop', timeout=10000)
    ok('Prefers oolong tea' in A.inner_text('.memchip.prop'), 'proposal chip shows the fact under the reply (A)')
    B.wait_for_selector('.memchip.prop', timeout=8000); ok(True, 'proposal chip synced to the other phone (B)')
    A.screenshot(path='/tmp/mem_a_proposal.png')
    B.evaluate("showView('settings'); spOpen('memory')"); B.wait_for_selector('#mempend .memcard', timeout=8000)
    ok('oolong' in B.inner_text('#mempend'), 'pending proposal listed in Settings > Memory (B)'); B.screenshot(path='/tmp/mem_b_pending.png', full_page=False)
    A.click('.memchip.prop button.keep'); A.wait_for_function("!document.querySelector('.memchip.prop')", timeout=6000)
    B.wait_for_function("document.querySelector('#memlist').innerText.includes('oolong')", timeout=8000)
    ok(True, 'kept fact appears in the other phone\'s memory list')
    B.evaluate("document.querySelector('#memset').scrollIntoView()"); time.sleep(.4); B.screenshot(path='/tmp/mem_b_list.png')

    # ---- 2. a NEW chat on the channel gets the fact injected, system message first, 'Used 1 memory' chip
    api(A, '/api/chat/_all/clear', 'POST', {}); time.sleep(.8)
    A.evaluate("showView('chat')"); time.sleep(.5)
    before = len(calls(False))
    send(A, "Which tea should I brew tonight?")
    row = calls(False)[-1] if len(calls(False)) > before else None
    ok(row is not None and row['messages'][0]['role'] == 'system' and 'oolong' in row['messages'][0]['content'], 'upstream request: memory is the FIRST message, a system message, with the fact')
    ok(sum(1 for m in row['messages'] if m['role'] == 'system') == 1, 'exactly one system message')
    A.wait_for_selector('.memchip:not(.prop)', timeout=6000)
    ok('used 1 memory' in A.inner_text('.memchip:not(.prop)').lower(), "'Used 1 memory' chip under the reply: " + A.inner_text('.memchip:not(.prop)'))
    A.screenshot(path='/tmp/mem_a_used.png')
    A.click('.memchip:not(.prop)'); A.wait_for_selector('dialog.sheet .memlines', timeout=4000); time.sleep(.3); A.screenshot(path='/tmp/mem_a_used_sheet.png')
    ok('oolong' in A.inner_text('dialog.sheet'), 'tapping the chip lists which memories were used')
    A.click('dialog.sheet .ln button'); ok('monas.memx' in A.evaluate("Object.keys(localStorage).join(' ')"), 'removing one for this chat is remembered'); A.keyboard.press('Escape'); time.sleep(.3)
    before = len(calls(False)); send(A, "And which tea tomorrow?")
    r2 = calls(False)[-1]
    ok(len(calls(False)) > before and r2['messages'][0]['role'] != 'system' or 'oolong' not in json.dumps(r2['messages'][0]), 'removed memory is left out of this chat afterwards')

    # ---- 3. mode on + undo
    api(A, '/api/memory/settings', 'PUT', {'auto_save': 'on'})
    rules({"if": "cello", "answer": add_fact("Plays the cello", "fact", "music")})
    send(A, "I also play the cello every weekend")
    A.wait_for_selector('.memchip.undo', timeout=10000); ok('Plays the cello' in A.inner_text('.memchip.undo'), "'on' mode saves directly and shows an Undo chip")
    A.screenshot(path='/tmp/mem_a_undo.png')
    ok('cello' in json.dumps(api(A, '/api/memory?q=cello')), 'fact is in the store')
    A.click('.memchip.undo button'); A.wait_for_function("!document.querySelector('.memchip.undo')", timeout=6000)
    ok(api(A, '/api/memory?q=cello')['total'] == 0, 'Undo removed it')

    # ---- 4. explicit remember (no model call)
    n_before = len(calls())
    send(A, "remember that I study Latin")
    ok('Saved to memory' in A.inner_text('#thread .msg.assistant:last-child'), 'remember command is confirmed in chat: ' + A.inner_text('#thread .msg.assistant:last-child')[:40])
    ok(len(calls()) == n_before, 'the command did not call a model')
    ok(api(A, '/api/memory?q=latin')['memories'][0]['text'] == 'Studies Latin', 'saved as a neutral fact')
    # remember this (long press / context menu on a user message)
    A.dispatch_event('#thread .msg.user:first-child', 'contextmenu'); A.wait_for_selector('dialog.sheet', timeout=3000); time.sleep(.3)
    A.screenshot(path='/tmp/mem_a_remember_this.png'); A.keyboard.press('Escape'); time.sleep(.3)

    # ---- 5. Settings panel: delete with confirm, filters, add
    A.evaluate("showView('settings'); spOpen('memory')"); A.wait_for_selector('#memlist .memitem', timeout=6000)
    A.fill('#memnew', 'I prefer window seats'); A.click('#memadd'); A.wait_for_function("document.querySelector('#memlist').innerText.includes('Prefers window seats')", timeout=6000)
    ok(True, "adding by hand rewrites 'I prefer' to a neutral fact")
    A.select_option('#memkind', 'preference'); time.sleep(.8); ok('window' in A.inner_text('#memlist') and 'Latin' not in A.inner_text('#memlist'), 'kind filter works'); A.select_option('#memkind', '')
    time.sleep(.5)
    A.evaluate("document.querySelector('#memset').scrollIntoView()"); time.sleep(.3); A.screenshot(path='/tmp/mem_a_settings.png')
    A.fill('#memq', 'latin'); time.sleep(.8); ok(A.locator('#memlist .memitem').count() == 1, 'search in memory'); A.fill('#memq', ''); time.sleep(.6)
    row = A.locator('#memlist .memitem', has_text='window seats'); row.locator('button', has_text='Delete').click()
    A.wait_for_selector('dialog.sheet', timeout=3000); A.screenshot(path='/tmp/mem_a_delete_confirm.png'); A.click('dialog.sheet button.bad')
    A.wait_for_function("!document.querySelector('#memlist').innerText.includes('window seats')", timeout=6000); ok(True, 'delete with confirmation')
    row = A.locator('#memlist .memitem', has_text='Latin'); row.locator('button', has_text='Pin').click(); A.wait_for_function("document.querySelector('#memlist .memitem .tag.pin')", timeout=5000); ok(True, 'pin')

    # ---- 6. export download
    with A.expect_download(timeout=8000) as dl: A.click('#memexpj')
    path = dl.value.path(); data = json.load(open(path)); ok(data['format'] == 'monas-memory' and len(data['memories']) >= 2, 'JSON export downloads: %d memories' % len(data['memories']))
    with A.expect_download(timeout=8000) as dl: A.click('#memexpm')
    ok(open(dl.value.path()).read().startswith('# monas memory'), 'markdown export downloads')

    # ---- 7. chat search + jump
    for i, t in enumerate(["We should plan the Kyoto trip for April", "Kyoto in April is lovely, cherry blossoms", "Book the ryokan near the station"]):
        api(A, f"/api/chat/trips/messages/trips-msg-{i:03d}-aaaa", 'PUT', {"role": "user" if i % 2 == 0 else "assistant", "content": t, "ts": time.time() - 100 + i})
    api(A, '/api/hub/channels/trips', 'PUT', {"local_only": False}); time.sleep(1.0)
    A.evaluate("showView('chat'); setChannel('')"); time.sleep(.5)
    A.click('#menu'); time.sleep(.6); A.fill('#dsearch', 'Kyoto April'); A.wait_for_selector('#dres button.hit', timeout=6000); time.sleep(.3)
    A.screenshot(path='/tmp/mem_a_search.png')
    ok('# trips' in A.inner_text('#dres').lower(), 'search results are grouped by chat')
    A.click('#dres button.hit >> nth=0'); A.wait_for_selector('#thread .msg.hl', timeout=8000); time.sleep(.5)
    ok(A.evaluate("channel") == 'trips', 'tapping a result opens that chat'); ok('Kyoto' in A.inner_text('#thread .msg.hl'), 'and highlights the message')
    A.screenshot(path='/tmp/mem_a_jump.png')

    # ---- 8. learn from past chats with a visible progress card
    for k in range(3):
        for i in range(4):
            api(A, f"/api/chat/past{k}/messages/past{k}-m{i:03d}-bbbb", 'PUT', {"role": "user" if i % 2 == 0 else "assistant", "content": f"chat {k} note {i} about gardening tomatoes", "ts": time.time() - 500 + i})
    rules({"if": "gardening", "answer": add_fact("Grows tomatoes in the garden", "fact", "garden")})
    open('/tmp/mem_delay', 'w').write('1.5'); api(A, '/api/memory/settings', 'PUT', {'auto_save': 'ask'})
    A.evaluate("showView('settings'); spOpen('memory')"); A.wait_for_selector('#minego', timeout=6000); A.evaluate("document.querySelector('#memmine').scrollIntoView()")
    A.click('#minego'); A.wait_for_selector('#memmine .memprog', timeout=6000); time.sleep(.6); A.screenshot(path='/tmp/mem_a_mining.png')
    ok('chat' in A.inner_text('#memmine') and ' of ' in A.inner_text('#memmine'), 'progress card: ' + A.inner_text('#memmine').replace('\n', ' | ')[:60])
    A.wait_for_function("document.querySelector('#memmine').innerText.includes('Found')", timeout=40000); time.sleep(.4)
    ok(True, 'summary: ' + A.inner_text('#memmine').split('\n')[0]); A.screenshot(path='/tmp/mem_a_mined.png')
    os.remove('/tmp/mem_delay')
    A.wait_for_selector('#mempend .memcard', timeout=6000); ok('tomatoes' in A.inner_text('#mempend'), 'mined facts wait as proposals')

    # ---- 9. forget everything needs the typed words
    A.evaluate("document.querySelector('#memforget').scrollIntoView()"); A.click('#memforget'); A.wait_for_selector('dialog.sheet input', timeout=3000)
    A.fill('dialog.sheet input', 'nope'); A.click('dialog.sheet button.bad'); time.sleep(.6)
    ok(api(A, '/api/memory/stats')['live'] >= 1, 'a wrong confirmation erases nothing')
    A.click('#memforget'); A.wait_for_selector('dialog.sheet input'); A.screenshot(path='/tmp/mem_a_forget.png'); A.fill('dialog.sheet input', 'forget everything'); A.click('dialog.sheet button.bad')
    A.wait_for_function("document.querySelector('#memlist').innerText.includes('Nothing saved yet')", timeout=6000); ok(api(A, '/api/memory/stats')['live'] == 0, 'forget everything with the typed confirmation')
    B.wait_for_function("document.querySelector('#memlist').innerText.includes('Nothing saved yet')", timeout=8000); ok(True, 'and the other phone updates live')
    A.screenshot(path='/tmp/mem_a_empty.png')

    # ---- 10. starter memory badge (separate seeded hub), dark mode + reduced motion
    S_ctx, S = mk(SEEDED, color_scheme='dark', reduced_motion='reduce')
    S.evaluate("showView('settings'); spOpen('memory')"); S.wait_for_selector('#memlist .memitem', timeout=8000)
    ok(S.locator('#memlist .tag.starter').count() > 0, "starter facts show a 'starter' badge"); ok(str(SEEDN) in S.inner_text('#memcap'), 'starter set count shown: ' + S.inner_text('#memcap'))
    S.evaluate("document.querySelector('#memset').scrollIntoView()"); time.sleep(.5); S.screenshot(path='/tmp/mem_s_dark_settings.png')
    S.evaluate("document.querySelector('#memseed').scrollIntoView()"); time.sleep(.3); S.screenshot(path='/tmp/mem_s_dark_actions.png')

    # ---- 11. desktop width
    D_ctx, D = mk(color_scheme='light', viewport={'width': 1280, 'height': 820}, has_touch=False, is_mobile=False)
    D.evaluate("showView('settings'); spOpen('memory')"); time.sleep(.8); D.evaluate("document.querySelector('#memset').scrollIntoView()"); time.sleep(.4); D.screenshot(path='/tmp/mem_d_settings.png')
    D.evaluate("showView('chat')"); time.sleep(.6); D.fill('#ssearch', 'Kyoto'); time.sleep(1.0); D.screenshot(path='/tmp/mem_d_search.png')
    br.close()
print('page errors:', errs[:5])
print('FAILED: %d' % len(fails), fails)
