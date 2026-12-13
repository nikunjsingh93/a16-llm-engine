# a long document with planted facts, follow-ups, a client that leaves, and the same question fresh and from kept state
import os,socket,json,time
from api import ask
x=open(os.path.join(os.path.dirname(__file__),"..","tests","text","pride-16k.txt"),encoding="utf8").read(); n=len(x)
d=x[:n//5]+"\n\n[Note: the locker code is 48213.]\n\n"+x[n//5:n*4//5]+"\n\n[Note: the meeting moved to Thursday in Oslo.]\n\n"+x[n*4//5:]
o=dict(reasoning_effort="off",temperature=0)
h=[{"role":"user","content":d+"\n\nTwo notes in brackets were hidden in this text. What do they say?"}]
m=ask(h,**o)
h+=[m,{"role":"user","content":"Which novel is the text from, and who are the two eldest Bennet sisters?"}]
a=ask(h,**o)
b=json.dumps(dict(messages=[{"role":"user","content":x[5000:]}],stream=True)).encode()
s=socket.create_connection(("127.0.0.1",8190)); s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:8190\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n"%len(b)+b); time.sleep(3); s.close()
t=time.time(); ask([{"role":"user","content":"Say hi."}],**o); print("answered %.1f s after the other client left"%(time.time()-t))
c=ask(h,**o); # (reading and writing round differently, so a near-tie may go the other way)
print("same reply when read afresh (a small difference is normal):",a["content"]==c["content"])
