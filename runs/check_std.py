import csv
from PIL import Image,ImageDraw,ImageFont
rows=list(csv.DictReader(open('assets/klein_quality256_capacity/train_enhanced.csv',encoding='utf8')))
rows=[r for r in rows if r['character'] in '卜广尽与万书为云无气开见门长东马车风发国实礼体学义齐尔乱乐飞']
out=Image.new('RGB',(1200,((len(rows)+9)//10)*82),'white')
d=ImageDraw.Draw(out)
for i,r in enumerate(rows):
 x,y=i%10*120,i//10*82
 d.text((x,y),str(i)+' '+r['character']+r['img_id'],font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',13),fill='black')
 for j,p in enumerate(['data/selection_8writers/imgs/'+r['img_id']+'.png',r['image_path']]):
  out.paste(Image.open(p).resize((58,58)),(x+j*59,y+20))
out.save('runs/check_std.png')
print(len(rows))
