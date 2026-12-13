# Pictures through the running server (needs Pillow): makes test pictures, asks about them, and checks the answers.
# PORT changes the port; another argument is a picture of yours to describe.
import base64,io,json,os,sys,time,urllib.request
from PIL import Image,ImageDraw,ImageFont
U="http://127.0.0.1:%s/v1/chat/completions"%os.environ.get("PORT","8190")
def part(im,kind="png"):
    if isinstance(im,str): d,kind=open(im,"rb").read(),"jpeg" if im.lower().endswith(("jpg","jpeg")) else "png"
    else: b=io.BytesIO(); im.save(b,kind); d=b.getvalue()
    return {"type":"image_url","image_url":{"url":f"data:image/{kind};base64,"+base64.b64encode(d).decode()}}
def ask(msgs,**k):
    k={"temperature":0,"max_tokens":300,"reasoning_effort":"off","chat_template_kwargs":{"enable_thinking":False},**k}
    r=urllib.request.Request(U,json.dumps(dict(messages=msgs,**k)).encode(),{"Content-Type":"application/json"}); t=time.time()
    d=json.load(urllib.request.urlopen(r)); e=time.time()-t
    return d["choices"][0]["message"]["content"],d["usage"],d.get("timings",{}),e
font=lambda n:ImageFont.truetype("arial.ttf",n)
def blank(w=640,h=480,c="white"): im=Image.new("RGB",(w,h),c); return im,ImageDraw.Draw(im)
red,_=blank(256,256,"red"); blue,_=blank(256,256,"blue")
note,d=blank(); d.text((40,60),"Invoice 48213",fill="black",font=font(48)); d.text((40,160),"Due: 17 March",fill="black",font=font(40)); d.text((40,260),"Total: $1,294.50",fill="darkgreen",font=font(40))
shapes,d=blank(); d.ellipse((40,40,180,180),fill="red"); d.rectangle((440,40,600,200),fill="blue"); d.polygon([(320,300),(240,440),(400,440)],fill="green")
chart,d=blank(800,600)
for i,(n,v) in enumerate([("Mon",120),("Tue",340),("Wed",210),("Thu",460),("Fri",90)]):
    x=80+i*140; d.rectangle((x,520-v,x+90,520),fill="steelblue"); d.text((x+15,530),n,fill="black",font=font(30)); d.text((x+15,485-v),str(v),fill="black",font=font(28))
small,d=blank(1600,1200)
for i in range(12): d.text((60,40+i*95),f"Line {i+1}: code {7*(i+3)**2+1000} is for room {i*13+5}",fill="black",font=font(30))
T=[("red",[red],"What colour is this picture? One word.",["red"]),
   ("blue, same question",[blue],"What colour is this picture? One word.",["blue"]),
   ("text",[note],"Read all the text in this picture.",["48213","17 march","1,294.50"]),
   ("shapes",[shapes],"Name each shape, its colour and where it is.",["red","circle","blue","green","triangle","left","right"]),
   ("chart",[chart],"Which day has the highest bar, which the lowest, and what are their values?",["thu","460","fri","90"]),
   ("fine print",[small],"What is the code in line 9, and for which room is it?",["1847","109"]),
   ("two pictures",[shapes,note],"How many pictures are there? For each, say in one sentence what it shows.",["invoice","triangle"])]
if __name__=="__main__":
    for a in sys.argv[1:]: x,u,t,e=ask([{"role":"user","content":[part(a),{"type":"text","text":"Describe this picture in detail."}]}]); print(ascii(x),u["prompt_tokens"],"tokens",f"{e:.1f} s")
    bad=0
    for n,im,q,w in T[2:5] if os.environ.get("QUICK") else T:
        x,u,t,e=ask([{"role":"user","content":[part(i) for i in im]+[{"type":"text","text":q}]}]); miss=[k for k in w if k not in x.lower()]; bad+=bool(miss)
        print("WRONG" if miss else "right",f"{n}: {u['prompt_tokens']} tokens, {e:.1f} s:",ascii(x),miss or "",flush=True)
    h=[{"role":"user","content":[part(note),{"type":"text","text":"What is the invoice number?"}]}]; x,*_=ask(h); h+=[{"role":"assistant","content":x},{"role":"user","content":"And when is it due?"}]
    x,u,t,e=ask(h); ok="17 march" in x.lower() or "march 17" in x.lower(); bad+=not ok; print("right" if ok else "WRONG",f"follow-up: {(u.get('prompt_tokens_details') or {}).get('cached_tokens')} of {u['prompt_tokens']} cached, {e:.1f} s:",ascii(x))
    print("all right" if not bad else f"{bad} wrong")
