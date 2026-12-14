from gradio_client import Client
from PIL import Image
c=Client("http://127.0.0.1:7863",verbose=False)
for w,s,txt in [(3,'0','飞流直下三千尺。'),(6,'8','飛流直下三千尺。'),(4,'3','明月幾時有，把酒問青天。不知天上宮闕，今夕是何年。龘')]:
 c.predict(w,api_name="/choose")
 a,msg,b,stats=c.predict(txt,s,w,'pred50k',0,4,1.,'heun',0.,True,api_name="/render")
 print(msg,stats)
 x,y=Image.open(a),Image.open(b)
 assert x.size==y.size
 print(x.size)
 y.thumbnail((1000,600));y.save(f"runs/gt_{w}.png")
