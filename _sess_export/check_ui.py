import json, urllib.request

url = "https://323cb187.r6.cpolar.top/config"
d = json.load(urllib.request.urlopen(url, timeout=30))
for c in d.get("components", []):
    p = c.get("props", {})
    lab = str(p.get("label", ""))
    if ("\u4e66\u5bb6" in lab) or ("Checkpoint" in lab):
        print(c.get("type"), "| label=", lab, "| value=", p.get("value"),
              "| choices=", str(p.get("choices"))[:200])
