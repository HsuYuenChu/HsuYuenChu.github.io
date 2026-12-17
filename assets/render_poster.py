import numpy as np, os, sys, io
from PIL import Image
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
HERE = os.path.dirname(os.path.abspath(__file__))
W,H = 1440,400
CX,CY = -0.7436438870371587, 0.13182590420531197
frac = 0.42
scale = 3.1*10**(-4.4*frac)
max_iter = min(560,int(110+105*frac*4.4))
PAL = sys.argv[1] if len(sys.argv) > 1 else 'gold'
if PAL == 'silver':
    stops=[(0.00,5,19,37),(0.30,11,48,89),(0.55,21,80,145),(0.75,110,126,148),(0.90,178,190,205),(1.00,236,240,246)]
    INTERIOR=(4,16,32); name='fractal-silver-poster.jpg'
else:
    stops=[(0.00,7,26,51),(0.30,18,58,99),(0.55,28,78,128),(0.75,140,125,74),(0.90,179,163,105),(1.00,233,220,180)]
    INTERIOR=(5,15,31); name='fractal-poster.jpg'
LUT=np.zeros((512,3),dtype=np.uint8)
for i in range(512):
    t=i/511; s=0
    while s<len(stops)-2 and t>stops[s+1][0]: s+=1
    t0,r0,g0,b0=stops[s]; t1,r1,g1,b1=stops[s+1]
    f=min(1.0,max(0.0,(t-t0)/(t1-t0)))
    LUT[i]=(r0+(r1-r0)*f,g0+(g1-g0)*f,b0+(b1-b0)*f)
px=(np.arange(W)/W-.5)*(W/H); py=(np.arange(H)/H-.5)
C=(CX+px[None,:]*scale)+1j*(CY+py[:,None]*scale)
z=np.zeros((H,W),dtype=np.complex128); n_esc=np.zeros((H,W),dtype=np.int32)
z_esc=np.zeros((H,W),dtype=np.complex128); escaped=np.zeros((H,W),dtype=bool)
with np.errstate(over='ignore',invalid='ignore'):
    for it in range(max_iter):
        active=~escaped
        if not active.any(): break
        z[active]=z[active]*z[active]+C[active]
        mag2=z.real*z.real+z.imag*z.imag
        newly=active&(mag2>16)
        if newly.any():
            n_esc[newly]=it+1; z_esc[newly]=z[newly]; escaped|=newly
        z[escaped]=0
interior=n_esc==0
smooth=np.zeros((H,W)); mag=np.abs(z_esc); ok=~interior
smooth[ok]=n_esc[ok]+1-np.log2(np.log(np.maximum(mag[ok],1.0000001))/2+1+1e-12)
idx=np.clip(((smooth%64)/64)**0.55*511,0,511).astype(np.int32)
frame=LUT[idx]; frame[interior]=INTERIOR
Image.fromarray(frame).save(os.path.join(HERE,name),quality=88)
print('poster saved', name)
