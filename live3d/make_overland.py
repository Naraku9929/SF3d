"""How overland.npz was made: the kinds of ground between the maps, from their own edges and a picture of the Rune map.

    python make_overland.py path/to/Rune_Map.webp

Not needed to play: without overland.npz, overland.py lets the maps' own edges run on into open sea. The points in P match
places on that one picture (506 x 348) with squares of the land; another picture needs other points."""
import numpy as np, sys
from PIL import Image, ImageDraw
from pathlib import Path
from atlas import Atlas
S=str(Path(__file__).parent / "evidence") + "/overland_"
Path(__file__).with_name("evidence").mkdir(exist_ok=True)
A=Atlas(Path('../SHININGF_U.68K').read_bytes())
AT={18:(0,0),19:(7,-35),21:(7,-69),20:(43,-71),25:(97,-66),22:(158,-62),23:(162,-26),24:(136,4)}
SRC={18:(1,0),19:(2,1),21:(3,0),20:(4,0),22:(6,0),23:(7,0),24:(8,0)}
X0,Y0,X1,Y1=-16,-86,208,38
P=[(95,288,8.5,22),(128,235,22,6),(172,297,28,25),(160,200,33.5,-8),(160,145,33.5,-26),(65,125,10,-32.5),(140,105,27.5,-41),(175,40,46,-67),(255,25,88,-70),(330,45,133,-58),(375,92,159.5,-46.5),(445,52,188,-59),(420,118,171.5,-32.5),(392,180,165,-20.5),(455,185,186.5,-10.5),(385,310,167,14.5)]
P=np.array(P,float); w=P[:,2:]; q=P[:,:2]
def U(d): return np.where(d>0,d*d*np.log(d+1e-9),0)
n=len(P); K=U(np.linalg.norm(w[:,None]-w[None],axis=2))+np.eye(n)*30; T=np.c_[np.ones(n),w]
M=np.block([[K,T],[T.T,np.zeros((3,3))]]); C=np.linalg.solve(M,np.r_[q,np.zeros((3,2))])
yy,xx=np.mgrid[Y0:Y1,X0:X1]; g=np.c_[xx.ravel()+.5,yy.ravel()+.5]
px=U(np.linalg.norm(g[:,None]-w[None],axis=2))@C[:n]+np.c_[np.ones(len(g)),g]@C[n:]; px=px.reshape(Y1-Y0,X1-X0,2)
im=np.asarray(Image.open(sys.argv[1] if len(sys.argv) > 1 else '../New folder/Rune_Map.webp').convert('RGB')).astype(int)
R,G,B=im[...,0],im[...,1],im[...,2]
cls=np.full(R.shape,-1); cls[(B>R+25)&(B>G)]=6; cls[(R>G+45)&(R>B+45)]=1; cls[(R>190)&(G>190)&(B<175)]=2; cls[(G>R+8)&(G>B+8)]=5
cls[:6]=6; cls[-6:]=6; cls[:,:6]=6; cls[:,-6:]=6
ids=[1,2,5,6]
from numpy.lib.stride_tricks import sliding_window_view as sw
votes=[]
for c in ids:
    m=np.pad((cls==c).astype(float),6,'edge'); I=np.pad(m.cumsum(0).cumsum(1),((1,0),(1,0))); k=13
    votes.append(I[k:,k:]-I[:-k,k:]-I[k:,:-k]+I[:-k,:-k])
rc=np.array(ids)[np.argmax(votes,0)]
ix=np.clip(px[...,0].round().astype(int),0,rc.shape[1]-1); iy=np.clip(px[...,1].round().astype(int),0,rc.shape[0]-1); rune=rc[iy,ix]
out=(px[...,0]<4)|(px[...,1]<4)|(px[...,0]>501)|(px[...,1]>343); rune[out]=6
t=np.full(rune.shape,-1); own=np.zeros(rune.shape,int)
for k,(ox,oy) in AT.items():
    if k in SRC:
        m=A.terrain(*SRC[k]); h,w_=m.shape; m=np.pad(m[1:-1,1:-1],1,'edge')
    else: m=np.full((16,56),6); h,w_=m.shape
    t[oy-Y0:oy-Y0+h,ox-X0:ox-X0+w_]=m; own[oy-Y0:oy-Y0+h,ox-X0:ox-X0+w_]=k
np.savez(S+'wide.npz',t=t,own=own,rune=rune)
COL={-1:(255,0,255),0:(255,255,255),1:(90,90,130),2:(90,200,40),3:(230,190,90),4:(200,160,80),5:(20,110,30),6:(50,90,220),7:(140,80,40),8:(200,0,200),9:(170,130,60)}
def show(a): 
    o=np.zeros(a.shape+(3,),np.uint8)
    for c,v in COL.items(): o[a==c]=v
    return Image.fromarray(o)
full=np.where(own>0,t,rune); s=6; W=show(full).resize((full.shape[1]*s,full.shape[0]*s),0); d=ImageDraw.Draw(W)
for k,(ox,oy) in AT.items(): 
    ys,xs=np.nonzero(own==k); d.rectangle((xs.min()*s,ys.min()*s,xs.max()*s+s,ys.max()*s+s),outline=(255,255,255)); d.text((xs.min()*s+4,ys.min()*s+4),str(k),fill=(255,255,255))
W.save(S+'wide0.png'); print(full.shape,np.unique(t))
# ---- fill: the pieces' own edges run on for a few squares, then the Rune map decides
import overland as O
H,W=O.NY*32,O.NX*32
def grid(a,f): 
    o=np.full((H,W),f); y,x=Y0-O.Y0,X0-O.X0; h=min(a.shape[0],H-y); w_=min(a.shape[1],W-x); o[y:y+h,x:x+w_]=a[:h,:w_]; return o
T_,OW,RU=grid(t,-1),grid(own,0),grid(rune,6)
OW[OW==25]=0
# no Metapha (it is under the sea at first), no specks
lab=np.zeros((H,W),int); seen=0
for y in range(H):
    for x in range(W):
        if RU[y,x]!=6 and not lab[y,x]:
            seen+=1; st=[(y,x)]; lab[y,x]=seen; c=[]
            while st:
                a_,b_=st.pop(); c.append((a_,b_))
                for d in ((0,1),(1,0),(0,-1),(-1,0)):
                    e=(a_+d[0],b_+d[1])
                    if 0<=e[0]<H and 0<=e[1]<W and RU[e]!=6 and not lab[e]: lab[e]=seen; st.append(e)
            if len(c)<400:
                for e in c: RU[e]=6
rng=np.random.RandomState(2)
F=np.where(OW>0,T_,-1); simple=lambda a: np.where(np.isin(a,(0,3,4)),2,np.where(a==9,1,a)); F=np.where(F>=0,simple(F),-1); known=F>=0
for ring,pr in enumerate((1,1,.7,.5,.25)):
    G=F.copy()
    for y,x in np.argwhere(~known):
        nb=[F[b,a] for b in range(max(0,y-1),min(H,y+2)) for a in range(max(0,x-1),min(W,x+2)) if F[b,a]>=0]
        if nb and rng.rand()<pr: G[y,x]=rng.choice(nb) if ring else max(set(nb),key=nb.count)
    F=G; known=F>=0
F=np.where(F<0,RU,F)
free=OW==0
for _ in range(2):  # majority of the 3x3 around, on invented squares only
    G=F.copy()
    for y,x in np.argwhere(free):
        q=F[max(0,y-1):y+2,max(0,x-1):x+2].ravel(); v=np.bincount(q); G[y,x]=v.argmax() if v.max()>=5 else F[y,x]
    F=G
# the reef town's little isle
F[-58-O.Y0-1:-58-O.Y0+1,132-O.X0:135-O.X0]=5
np.savez_compressed('overland.npz',ground=F.astype(np.uint8))
show(F).resize((W*6,H*6),0).save(S+'wide1.png'); print(F.shape,[(v,(F==v).sum()) for v in np.unique(F)])
# the river from Manarina's lake runs on into Alterone's
z=np.load('overland.npz')['ground']
for y,xs in ((-3,(22,23)),(-2,(23,24,25)),(-1,(25,26,27))):
    for x in range(20,30):
        z[y-O.Y0,x-O.X0]=6 if x in xs else 2
np.savez_compressed('overland.npz',ground=z)
# wherever a map ends in open sea, the sea goes on: invented land straight out from it is removed
z=np.load('overland.npz')['ground']; n=0
for k in SRC:
    ys,xs=np.nonzero(OW==k); a0,b0,a1,b1=xs.min(),ys.min(),xs.max(),ys.max()
    for y in range(b0,b1+1):
        for x,d in ((a0,-1),(a1,1)):
            if T_[y,x]==6 and OW[y,x]==k:
                q=x+d
                while 0<=q<W and OW[y,q]==0 and abs(q-x)<14: n+=z[y,q]!=6; z[y,q]=6; q+=d
    for x in range(a0,a1+1):
        for y,d in ((b0,-1),(b1,1)):
            if T_[y,x]==6 and OW[y,x]==k and not (k in(18,19) and (d==-1 if k==18 else d==1)):
                q=y+d
                while 0<=q<H and OW[q,x]==0 and abs(q-y)<14: n+=z[q,x]!=6; z[q,x]=6; q+=d
np.savez_compressed('overland.npz',ground=z); print('cleared',n); show(z).resize((W*6,H*6),0).save(S+'wide1.png')
z=np.load('overland.npz')['ground']
z[14-O.Y0:,32-O.X0:60-O.X0]=6; z[20-O.Y0:,130-O.X0:]=6
np.savez_compressed('overland.npz',ground=z)
