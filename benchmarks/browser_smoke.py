"""Optional browser test. Run from repository root in a clean local checkout."""
import os, sys, time, subprocess, urllib.request, socket
from playwright.sync_api import sync_playwright
with socket.socket() as s:
    s.bind(('127.0.0.1',0))
    port = s.getsockname()[1]
origin='http://127.0.0.1:'+str(port)
server = subprocess.Popen([sys.executable,'-m','uvicorn','api:app','--port',str(port),'--host','127.0.0.1'],env={**os.environ, 'MINILM_DIR':'cache/browser-smoke-no-model'})
try:
    for _ in range(60):
        try:
            if urllib.request.urlopen(origin+'/health',timeout=1).status == 200: break
        except OSError: time.sleep(.25)
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path=os.getenv('CHROMIUM_BIN'),headless=True,args=['--disable-gpu'])
        tab=browser.new_page(viewport={"width":1440,"height":1000})
        tab.set_default_timeout(6000)
        errors=[]
        tab.on("pageerror",lambda e: errors.append(str(e)))
        tab.route("**/*",lambda route:route.continue_() if route.request.url.startswith(origin+'/') else route.abort())
        tab.goto(origin+'/documents')
        tab.click('#load-samples')
        tab.click('#build-index')
        tab.select_option('#retrieval-mode',label='Iterative graph')
        tab.fill('#doc-question','Which reservoir supports the plant operated by the company owned by Aster Holdings?')
        tab.click('#doc-search button')
        tab.wait_for_selector('.path-answer')
        assert tab.inner_text('.path-answer')=='Echo Reservoir'
        assert tab.locator('.path-steps li').count()==3
        tab.locator('.path-steps button').first.click()
        tab.wait_for_function("document.querySelector('#passage-text').textContent.includes('Aster Holdings owns')")
        tab.keyboard.press('Escape')
        tab.fill('#doc-question','What was the revenue of Aster Holdings in 2025?')
        with tab.expect_response(origin+'/documents/search') as resp:tab.click('#doc-search button')
        result=resp.value.json()['result']
        assert not result['answer'] and result['reasoning']['status']=='unsupported'
        tab.wait_for_selector(".path-answer",state="detached")
        assert "The local reader could not match" in tab.inner_text("body")
        tab.fill("#doc-question","Which water source does Cedar Plant rely on?")
        tab.click("#doc-search button")
        tab.wait_for_selector(".path-answer")
        assert tab.inner_text(".path-answer")=="Echo Reservoir"
        tab.click(".path-steps button")
        tab.wait_for_function("document.querySelector('#passage-text').textContent.includes('Echo Reservoir')")
        tab.keyboard.press("Escape")
        with tab.expect_response(origin+'/documents/session') as deletion:
            tab.click('#delete-workspace')
        assert deletion.value.json()['deleted']
        tab.goto(origin+'/benchmarks')
        assert '61/120' in tab.inner_text('body') and '45/60' in tab.inner_text('body')
        assert not errors,errors
        print("Browser smoke PASS",browser.version)
        browser.close()
finally:
    server.terminate()
    server.wait(timeout=10)
