from playwright.sync_api import sync_playwright
from pathlib import Path
import joblib,numpy as np
from prepare import clean
model=joblib.load('model.joblib')
Path('demo').mkdir(exist_ok=True)
with sync_playwright() as pw:
    browser=pw.chromium.launch(channel='msedge',headless=True)
    p=browser.new_page(viewport={'width':1120,'height':685})
    p.goto(Path('Lirika.html').resolve().as_uri())
    p.click('#sample')
    p.screenshot(path='demo/01.png')
    for i,t in enumerate([p.input_value('#song'),'Бит на районе качает квартал, я забираю свой микрофон, брат, мы на студии пишем свой трек, мой флоу летит за бетонный забор']):
        p.fill('#song',t)
        p.click('#go')
        print(p.inner_text('#result'))
        np.testing.assert_allclose(p.evaluate('s=>predict(s)',t),model.predict_proba([clean(t)])[0],atol=1e-10)
        p.screenshot(path=f'demo/0{i+2}.png')
    for t in ['','ангел','123!!!','just some words in english only','фывапролд '*6,'дом '*1501]:
        p.fill('#song',t)
        p.click('#go')
        assert 'Проверьте' in p.inner_text('#result')
        if not t:p.screenshot(path='demo/04.png')
    p.click('#clear')
    assert not p.input_value('#song')
    browser.close()
