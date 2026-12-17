import numpy as np, subprocess, sys, io, os, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1440, 400
FPS = 12
DUR = 30
N = FPS * DUR
CX, CY = -0.7436438870371587, 0.13182590420531197
ASPECT = W / H

START = int(sys.argv[1]) if len(sys.argv) > 1 else 0
END = int(sys.argv[2]) if len(sys.argv) > 2 else N
out = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, 'fractal.mp4')
PAL = sys.argv[4] if len(sys.argv) > 4 else 'gold'

if PAL == 'silver':
    stops = [(0.00,5,19,37),(0.30,11,48,89),(0.55,21,80,145),
             (0.75,110,126,148),(0.90,178,190,205),(1.00,236,240,246)]
    INTERIOR = (4,16,32)
else:
    stops = [(0.00,7,26,51),(0.30,18,58,99),(0.55,28,78,128),
             (0.75,140,125,74),(0.90,179,163,105),(1.00,233,220,180)]
    INTERIOR = (5,15,31)
LUT = np.zeros((512,3), dtype=np.uint8)
for i in range(512):
    t = i/511
    s = 0
    while s < len(stops)-2 and t > stops[s+1][0]: s += 1
    t0,r0,g0,b0 = stops[s]; t1,r1,g1,b1 = stops[s+1]
    f = min(1.0, max(0.0, (t-t0)/(t1-t0)))
    LUT[i] = (r0+(r1-r0)*f, g0+(g1-g0)*f, b0+(b1-b0)*f)

px = (np.arange(W)/W - .5) * ASPECT
py = (np.arange(H)/H - .5)

ff = r'C:\Users\asus\AppData\Local\KeyShot12\bin\ffmpeg.exe'
cmd = [ff,'-y','-f','rawvideo','-vcodec','rawvideo','-s',f'{W}x{H}','-pix_fmt','rgb24',
       '-r',str(FPS),'-i','-','-an','-vcodec','libx264','-pix_fmt','yuv420p',
       '-crf','21','-preset','fast','-threads','2','-movflags','+faststart',out]
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

t_start = time.time()
for f in range(START, END):
    frac = f / N
    scale = 3.1 * 10**(-4.4*frac)
    max_iter = min(560, int(110 + 105*frac*4.4))
    c = (CX + px[None,:]*scale) + 1j*(CY + py[:,None]*scale)
    z = np.zeros((H,W), dtype=np.complex128)
    n_esc = np.zeros((H,W), dtype=np.int32)
    z_esc = np.zeros((H,W), dtype=np.complex128)
    escaped = np.zeros((H,W), dtype=bool)
    z_ref = np.zeros((H,W), dtype=np.complex128)
    with np.errstate(over='ignore', invalid='ignore'):
        for it in range(max_iter):
            active = ~escaped
            if not active.any(): break
            if it % 20 == 0:
                z_ref[active] = z[active]
            z[active] = z[active]*z[active] + c[active]
            mag2 = z.real*z.real + z.imag*z.imag
            newly = active & (mag2 > 16)
            if newly.any():
                n_esc[newly] = it+1
                z_esc[newly] = z[newly]
                escaped |= newly
            if it % 20 == 19:
                d = z - z_ref
                period = active & (d.real*d.real + d.imag*d.imag < 1e-24)
                escaped |= period
            z[escaped] = 0
    interior = n_esc == 0
    smooth = np.zeros((H,W))
    mag = np.abs(z_esc)
    ok = ~interior
    smooth[ok] = n_esc[ok] + 1 - np.log2(np.log(np.maximum(mag[ok],1.0000001))/2 + 1 + 1e-12)
    idx = np.clip(((smooth % 64)/64)**0.55 * 511, 0, 511).astype(np.int32)
    frame = LUT[idx]
    frame[interior] = INTERIOR
    if frac > .96: k = 1-(frac-.96)/.04
    elif frac < .03: k = frac/.03
    else: k = 1.0
    if k < 1.0:
        frame = (frame.astype(np.float32)*k + np.array(INTERIOR)*(1-k)).astype(np.uint8)
    proc.stdin.write(frame.tobytes())
    if (f-START) % 30 == 0:
        print(f'frame {f}/{N}  elapsed {time.time()-t_start:.0f}s', flush=True)

proc.stdin.close()
proc.wait()
print('video done', os.path.getsize(out)//1024, 'KB', flush=True)
