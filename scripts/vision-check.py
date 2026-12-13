# The vision tower in numpy, straight from its definition in f32, to check `a16 see` against (needs numpy and Pillow).
#   python scripts/vision-check.py <mmproj.gguf> <picture.png, sides multiples of 32> <out.f32> [rows of a16 see out=]
# With the last argument it compares; without, it only writes its rows.
import struct,sys,numpy as np
from PIL import Image
f=open(sys.argv[1],"rb"); r=lambda s:struct.unpack("<"+s,f.read(struct.calcsize(s)))[0]
st=lambda:f.read(r("Q")).decode()
T={0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
def v(t):
    if t==8:return st()
    if t==9:
        t=r("I");return [v(t) for _ in range(r("Q"))]
    return r(T[t])
f.read(8);nt=r("Q");nk=r("Q")
for _ in range(nk): st();v(r("I"))
I={}
for _ in range(nt):
    n=st();d=[r("Q") for _ in range(r("I"))];t=r("I");I[n]=(d,t,r("Q"))
base=(f.tell()+31)//32*32
mm=np.memmap(sys.argv[1],"u1")
def w(n):
    d,t,o=I[n]; c=int(np.prod(d)); a=np.frombuffer(mm[base+o:base+o+c*(2 if t else 4)].tobytes(),"f2" if t else "f4")
    return a.astype("f4").reshape(d[::-1])
im=np.asarray(Image.open(sys.argv[2]).convert("RGB")).astype("f4")/127.5-1
H,W=im.shape[:2];ph,pw=H//16,W//16
xy=[(bx*2+dx,by*2+dy) for by in range(ph//2) for bx in range(pw//2) for dy in (0,1) for dx in (0,1)]
P=np.stack([im[y*16:y*16+16,x*16:x*16+16].transpose(2,0,1).ravel() for x,y in xy])
K=(w("v.patch_embd.weight")+w("v.patch_embd.weight.1")).reshape(1152,-1)
x=P@K.T; print("patch",x.sum(),np.sqrt((x**2).mean()))
x+=w("v.patch_embd.bias"); pos=w("v.position_embd.weight").reshape(48,48,1152)
def at(i,d):
    s=i*47/(d-1); a=int(s); return a,min(a+1,47),s-a
for t,(a,b) in enumerate(xy):
    x0,x1,fx=at(a,pw);y0,y1,fy=at(b,ph)
    x[t]+=(pos[y0,x0]*(1-fx)+pos[y0,x1]*fx)*(1-fy)+(pos[y1,x0]*(1-fx)+pos[y1,x1]*fx)*fy
p=lambda n,a:print(n,"sum %.4f abs %.4f rms %.6f"%(a.sum(dtype="f8"),np.abs(a).sum(dtype="f8"),np.sqrt((a**2).mean())))
p("inp",x)
ln=lambda x,n:(x-x.mean(1,keepdims=1))/np.sqrt(x.var(1,keepdims=1)+1e-6)*w(n+".weight")+w(n+".bias")
g=lambda v:.5*v*(1+np.tanh(.7978846*v*(1+.044715*v*v)))
fr=10000.0**(-np.arange(18)/18); X=np.array(xy,float)
th=np.concatenate([X[:,1:]*fr,X[:,:1]*fr],1); C=np.cos(th)[None];Sn=np.sin(th)[None]
rot=lambda q:np.concatenate([q[...,:36]*C-q[...,36:]*Sn,q[...,:36]*Sn+q[...,36:]*C],-1)
for l in range(27):
    b=f"v.blk.{l}."
    q=ln(x,b+"ln1")@w(b+"attn_qkv.weight").T+w(b+"attn_qkv.bias")
    q,k,vv=[a.reshape(-1,16,72).transpose(1,0,2) for a in np.split(q,3,1)]
    q,k=rot(q),rot(k)
    if l<2:p("qkv",np.concatenate([q,k,vv]))
    s=q@k.transpose(0,2,1)/72**.5; s=np.exp(s-s.max(-1,keepdims=1)); s/=s.sum(-1,keepdims=1)
    a=(s@vv).transpose(1,0,2).reshape(-1,1152)
    if l<2:p("attn",a)
    x=x+a@w(b+"attn_out.weight").T+w(b+"attn_out.bias"); y=ln(x,b+"ln2")
    if l<2:p("ln2",y)
    x=x+g(y@w(b+"ffn_up.weight").T+w(b+"ffn_up.bias"))@w(b+"ffn_down.weight").T+w(b+"ffn_down.bias")
    if l<2:p("res2",x)
y=ln(x,"v.post_ln").reshape(-1,4608)
e=g(y@w("mm.0.weight").T+w("mm.0.bias"))@w("mm.2.weight").T+w("mm.2.bias")
e.astype("f4").tofile(sys.argv[3])
if len(sys.argv)>4:
    a=np.fromfile(sys.argv[4],"f4").reshape(e.shape); c=(a*e).sum(1)/np.linalg.norm(a,axis=1)/np.linalg.norm(e,axis=1)
    print("against",sys.argv[4],"cosine: least %.5f, mean %.5f; relative error %.5f"%(c.min(),c.mean(),np.linalg.norm(a-e)/np.linalg.norm(e)))
