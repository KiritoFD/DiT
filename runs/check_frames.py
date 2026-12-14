from playwright.sync_api import sync_playwright
import sys,time
with sync_playwright() as p:
 b=p.chromium.launch()
 page=b.new_page(viewport={'width':1300,'height':1100},ignore_https_errors=True)
 page.on('pageerror',lambda x:print(str(x)[:200]))
 page.goto(sys.argv[1],wait_until="domcontentloaded",timeout=45000)
 page.locator('#generate-sentence').wait_for(timeout=45000)
 page.locator('textarea').first.fill("清風明月山高水長天地人心")
 t=time.monotonic()
 page.locator('#generate-sentence').click()
 last=None
 for _ in range(480):
  a=page.evaluate("""()=>{let x=document.querySelector('#live-preview img, #sentence-output img');return [document.querySelectorAll('textarea')[1]?.value,x?.naturalWidth,x?.src.length,x?.getBoundingClientRect().height]}""")
  if last!=a:
   print(round(time.monotonic()-t,1),a,flush=True)
   last=a
   if a[1] and '12/12' not in a[0]:page.screenshot(path='runs/live_mid.png')
  if '12/12' in a[0] and a[1]:break
  page.wait_for_timeout(120)
 page.screenshot(path='runs/live_end.png')
 b.close()

