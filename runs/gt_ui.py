from playwright.sync_api import sync_playwright
with sync_playwright() as p:
 b=p.chromium.launch()
 page=b.new_page(viewport={"width":1300,"height":1200})
 page.goto("http://127.0.0.1:7861/",wait_until="domcontentloaded")
 page.get_by_text("生成句幅",exact=True).click(timeout=15000)
 page.locator("#reference-output img").first.wait_for(timeout=60000)
 page.wait_for_timeout(500)
 print(page.locator("textarea").evaluate_all("(ls)=>ls.map(x=>x.value)"))
 page.screenshot(path="runs/gt_ui.png",full_page=True)
 b.close()
