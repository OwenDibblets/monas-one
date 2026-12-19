"""Playwright check of the merged transcript on a phone viewport (390x820). Start with start_merge.sh first.
  python e2e_merge.py  -> prints PASS/FAIL lines, writes /tmp/merge_*.png"""
import json, os, re, sys, time
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

URL = 'http://127.0.0.1:1280/'
os.makedirs('/tmp/merge_shots', exist_ok=True)
files = []
for n in range(1, 31):
    im = Image.new('RGB', (300 + n, 640), 'white'); d = ImageDraw.Draw(im); d.text((20, 20), f'screenshot {n}', fill='black'); d.rectangle((20, 60, 250, 120), fill=(120, 160, 255))
    pth = f'/tmp/merge_shots/shot_{n:03d}.png'; im.save(pth); files.append(pth)
open('/tmp/merge2_fail', 'w').write('20\n')
errs = []; bad = [0]
def ok(c, m):
    print(('PASS ' if c else 'FAIL ') + m); bad[0] += (not c)

def msg(k):
    return "Yeah it's amazing claire" if k == 12 else f"message number {k} about the weekend plans and a bit more text {k * 13}"

with sync_playwright() as pw:
    br = pw.chromium.launch()
    c = br.new_context(viewport={'width': 390, 'height': 820}, has_touch=True, is_mobile=True); A = c.new_page()
    A.on('pageerror', lambda e: errs.append(str(e))); A.on('console', lambda m: errs.append(m.text) if m.type == 'error' else None)
    A.goto(URL); A.wait_for_function("S.live===true", timeout=8000)
    A.click('#plus'); A.wait_for_selector('#plusmenu:not([hidden])'); A.click('#pm-import'); A.wait_for_selector('#bfile', state='attached')
    A.set_input_files('#bfile', files); time.sleep(1.5)
    A.fill('#bme', 'Owen'); A.fill('#bthem', 'Claire')
    A.screenshot(path='/tmp/merge_1_sheet.png')
    A.click('#bgo')
    A.wait_for_function("document.body.innerText.includes('Transcribing')", timeout=20000); time.sleep(.6)
    A.screenshot(path='/tmp/merge_2_progress.png')
    A.wait_for_selector('#tview', timeout=90000)
    A.wait_for_selector('#jmanifest', timeout=10000)
    time.sleep(.8)
    man = A.inner_text('#jmanifest'); print('manifest:', man)
    ok(man.startswith('29 of 30 read') and 'unread (20)' in man and '1 item to check' in man.replace('\n', ' '), 'done view manifest numbers')
    txt = A.inner_text('#tview'); lines = [l for l in txt.split('\n') if l.strip()]
    print(lines[:3], lines[-2:])
    ok(lines[0] == '30 screenshots · 29 read · 1 unread (20) · 1 item to check', 'transcript header line: ' + lines[0])
    body = [l for l in lines[1:]]
    spoken = [l for l in body if not l.startswith('---') and not l.startswith('[GAP')]
    want_ks = [k for k in range(1, 154) if k not in (99, 100)]
    ok(len(spoken) == len(want_ks), f'{len(spoken)} messages, expected {len(want_ks)} (deduplicated)')
    ok(all(l.split(': ', 1)[1].rstrip(' \u2691').startswith(msg(k)[:25]) for l, k in zip(spoken, want_ks)), 'order and text exact')
    ok(all(l.startswith('Claire: ') == (k % 3 == 0) and l.startswith(('Claire: ', 'Owen: ')) for l, k in zip(spoken, want_ks)), 'speaker follows the side everywhere')
    ok('[GAP: screenshot 20 not read]' in body and body.index('[GAP: screenshot 20 not read]') == body.index([l for l in body if 'number 98 ' in l][0]) + 1, 'GAP line sits after message 98')
    ok(sum(1 for l in body if l.startswith('---')) == 2, 'two date separators, not repeated')
    ok(any(l.startswith("Claire: Yeah it's amazing claire") and l.endswith('\u2691') for l in body), 'check-speaker flag shown')
    ok(not any('[cut]' in l for l in body), 'all cut messages were completed')
    ok(not any('[chunk' in l for l in body), 'no old chunk marker')
    A.screenshot(path='/tmp/merge_3_done.png')
    A.evaluate("document.querySelector('#tview').scrollTop=0")
    A.screenshot(path='/tmp/merge_3b_viewer_top.png')
    btns = A.evaluate("[...document.querySelectorAll('dialog.bsheet button')].map(b=>b.textContent)")
    print('buttons:', btns)
    ok(all(x in btns for x in ('Copy', 'Download .txt', 'Download .jsonl', 'View report', 'Use in this chat', 'Delete')), 'viewer buttons')
    A.evaluate("document.querySelector('dialog.bsheet').scrollTo(0, 99999)")
    A.screenshot(path='/tmp/merge_3c_buttons.png')
    # jsonl download
    with A.expect_download() as dl:
        A.click('#jjsonl')
    path = dl.value.path(); name = dl.value.suggested_filename
    rows = [json.loads(l) for l in open(path).read().splitlines()]
    ok(name.endswith('.jsonl') and len(rows) == len(want_ks) + 3, f'jsonl download {name}, {len(rows)} rows')
    r5 = [r for r in rows if r['text'] == msg(7)][0]
    ok(r5['speaker'] == 'Owen' and r5['side'] == 'right' and r5['sources'] == [1, 2] and r5['speaker_method'] == 'alignment' and r5['speaker_confidence'] == 1.0, f'jsonl record {r5}')
    r12 = [r for r in rows if r['text'].startswith("Yeah")][0]
    ok(r12['flags'] == ['check-speaker'] and r12['speaker_confidence'] == 0.5 and r12['speaker'] == 'Claire', 'flagged jsonl record')
    # txt download
    with A.expect_download() as dl:
        A.click('#jdown')
    t = open(dl.value.path()).read()
    ok(t.startswith('30 screenshots') and dl.value.suggested_filename.endswith('.txt'), 'txt download')
    # report view
    A.click('#jreport'); A.wait_for_selector('#rview', timeout=8000); time.sleep(.5)
    rep = A.inner_text('#rview'); print(rep[:600])
    ok('Import report' in rep and 'unread: 1' in rep and '20: other' in rep and 'check-speaker' in rep, 'report view content')
    A.screenshot(path='/tmp/merge_4_report.png')
    A.click('#rclose'); time.sleep(.4)
    # use in chat: the pinned text is clean
    A.click('#juse'); time.sleep(1)
    ok(A.query_selector('#ctxbar:not([hidden])') is not None, 'ctx bar shown'); A.screenshot(path='/tmp/merge_5_ctxbar.png')
    print('ctxbar:', A.inner_text('#ctxbar').replace('\n', ' '))
    A.fill('#input', 'what did claire say'); A.click('#send'); time.sleep(3)
    pinned = open('/tmp/merge2_pinned.txt').read()
    ok('\u2691' not in pinned and '[cut]' not in pinned and '(1 item flagged)' in pinned and '30 screenshots · 29 read · 1 unread (20)' in pinned, 'pinned context text is the clean transcript')
    ok('1 item to check' not in pinned and 'Claire: Yeah' in pinned, 'pinned: no item count line, messages present')
    A.screenshot(path='/tmp/merge_6_chat.png')
    # settings list shows the job; reopen the sheet from the context bar
    A.click('#ctxview'); A.wait_for_selector('#jmanifest'); time.sleep(.5); A.screenshot(path='/tmp/merge_7_reopen.png')
    # desktop-ish narrow check: dark mode
    c2 = br.new_context(viewport={'width': 390, 'height': 820}, has_touch=True, is_mobile=True, color_scheme='dark'); B = c2.new_page()
    B.goto(URL); B.wait_for_function("S.live===true", timeout=8000); time.sleep(1)
    B.click('#ctxview') if B.query_selector('#ctxview') else None
    time.sleep(1); B.screenshot(path='/tmp/merge_8_dark.png')
    print('errors', errs); ok(not errs, 'no console errors')
    br.close()
sys.exit(1 if bad[0] else 0)
