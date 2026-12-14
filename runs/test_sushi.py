from playwright.sync_api import sync_playwright
with sync_playwright() as p:
 b=p.chromium.launch()
 page=b.new_page()
 page.goto('http://127.0.0.1:7861/',wait_until='domcontentloaded')
 page.locator('#writer-radio').wait_for(timeout=15000)
 for name in '苏轼 怀素 欧阳询 苏轼 王羲之 颜真卿 米芾 宋徽宗 黄庭坚 苏轼'.split():
  page.locator('#writer-radio').get_by_text(name,exact=True).click()
  page.wait_for_timeout(700)
  print(name,page.locator('#script-radio').inner_text(),page.locator('#script-radio label').evaluate_all('(ls)=>ls.map(x=>[x.innerText,x.style.display,x.querySelector("input")?.checked])'),page.locator('input[type=radio]:checked').evaluate_all('(ls)=>ls.map(x=>x.value)'),flush=True)
  wanted={'王羲之':['楷书','行书'],'怀素':['草书'],'欧阳询':['楷书'],'宋徽宗':['楷书'],'颜真卿':['楷书']}.get(name,['行书'])
  assert page.locator('#script-radio').inner_text().splitlines()[1:]==wanted
  assert page.locator('#script-radio input:checked').count()==1
  assert page.locator('input[type=radio]:checked').last.input_value()==('110k' if name=='怀素' else 'pred50k')
 page.get_by_text('生成句幅',exact=True).click()
 page.locator('#sentence-output img').first.wait_for(timeout=90000)
 page.wait_for_timeout(500)
 print(page.locator('textarea').evaluate_all('(ls)=>ls.map(x=>x.value)'))
 page.screenshot(path="runs/sushi.png")
 b.close()
