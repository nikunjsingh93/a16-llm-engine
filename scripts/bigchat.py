# fills a long context: python scripts/bigchat.py <text file> <characters> (about 3 a token for code, 4 for prose; the
# server's ctx must hold it). Five planted notes, a follow-up, a picture, and the least memory that was free.
import base64,ctypes,os,sys,threading,time
from api import ask
class M(ctypes.Structure): _fields_=[("n",ctypes.c_ulong),("load",ctypes.c_ulong)]+[(k,ctypes.c_ulonglong) for k in ("total","free","pt","pf","vt","vf","x")]
def free():
    m=M(); m.n=ctypes.sizeof(m); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.free/2**30
low=[free()]
def watch():
    while 1: low[0]=min(low[0],free()); time.sleep(0.5)
threading.Thread(target=watch,daemon=True).start()
x=open(sys.argv[1],encoding="utf8").read(); n=int(sys.argv[2]); assert len(x)>=n; x=x[:n]
notes=[("locker code","48213"),("courier's name","Ottoline"),("meeting city","Oslo"),("boat's colour","vermilion"),("spare key's drawer","seventh")]
d="".join(x[n*i//5:n*i//5+n//10]+f"\n\n[Note: the {k} is {v}.]\n\n"+x[n*i//5+n//10:n*(i+1)//5] for i,(k,v) in enumerate(notes))
o=dict(reasoning_effort="off",temperature=0)
def right(m): return sum(v.lower() in m["content"].lower() for _,v in notes)
print("free before: %.1f GB"%low[0])
h=[{"role":"user","content":d+"\n\nFive notes in brackets, [Note: ...], were hidden in this text. List what each says."}]
t=time.time(); m=ask(h,max_tokens=300,**o); print("%d of 5 notes right, %.0f s; least free %.1f GB"%(right(m),time.time()-t,low[0]))
h+=[m,{"role":"user","content":"Only the courier's name, please."}]
t=time.time(); m=ask(h,max_tokens=50,**o); print("follow-up","right" if "ottoline" in m["content"].lower() else "WRONG","%.1f s"%(time.time()-t))
p=base64.b64encode(open(os.path.join(os.path.dirname(__file__),"..","tests","pictures","color.jpg"),"rb").read()).decode()
h+=[m,{"role":"user","content":[{"type":"text","text":"Describe this picture in one sentence."},{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+p}}]}]
ask(h,max_tokens=80,**o); print("least free %.1f GB, now %.1f GB"%(low[0],free()))
