from gradio_client import Client
from PIL import Image
c=Client("http://127.0.0.1:7860",verbose=False)
print(c.predict(6,api_name="/choose"),c.predict(1,api_name="/choose"))
for txt,s,w,name,steps in [('飛鷺天地龍後蔔廣','8',6,'pred50k',10),('書法','0',2,'110k',10),('清風明月','0',0,'pred50k',50),('永和九年歲在癸丑暮春之初會于會稽山陰之蘭亭修禊事也群賢畢至少長咸集此地有崇山峻嶺茂林修竹又有清流激湍映帶左右引以為流觴曲水列坐其次雖無絲竹管弦之盛一觴一詠亦足以暢敘幽情𠮷龘靐','3',1,'pred50k',20)]:
 print(c.predict(w,api_name='/choose'))
 p,msg=c.predict(txt,s,w,name,0,steps,1.0,'heun',0.0,False,api_name='/render')
 im=Image.open(p).convert('RGBA')
 print(len(txt),msg,im.size,flush=True)
 for i in range(len(txt)):
  n=8 if len(txt)<=64 else 16
  x,y=24+i%n*266,24+i//n*266
  assert im.crop((x,y,x+256,y+256)).getchannel('A').getbbox(),i
 im.thumbnail((1300,750))
 im.save('runs/pred50k_'+s+name+'.png')

