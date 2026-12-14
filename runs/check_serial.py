from gradio_client import Client
from PIL import Image
c=Client("https://declared-expert-beads-scored.trycloudflare.com",verbose=False)
for w,s,txt in [(3,'0','清風明月'),(6,'8','天地'),(4,'3','蘇軾')]:
 c.predict(w,api_name="/choose")
 j=c.submit(txt,s,w,'pred50k',0,12,1.,'heun',0.,False,api_name="/render")
 for a,msg,b,stats in j:
  print(msg,flush=True)
 print(stats,Image.open(a).size,Image.open(b).size,flush=True)
