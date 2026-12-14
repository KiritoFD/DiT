from gradio_client import Client
from PIL import Image
import requests
url="https://declared-expert-beads-scored.trycloudflare.com"
r=requests.get(url+'/config',timeout=15)
print(r.status_code,r.text[:60])
print([(x['props']['label'],x['props']['value']) for x in r.json()['components'] if x['type']=='radio'][:3])
c=Client(url,verbose=False)
p,msg=c.predict("飞流直下三千尺。","0",3,"pred50k",0,50,1.0,"heun",0,True,api_name="/render")
im=Image.open(p).convert("RGBA")
print(msg,im.size)
assert all(im.crop((24+i*266,24,280+i*266,280)).getchannel('A').getbbox() for i in range(7))
im.save("runs/pred_public.png")
