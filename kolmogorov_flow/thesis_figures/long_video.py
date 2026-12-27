# Smooth videos of the common test (Code 157e): python long_video.py forecast <npz of extract_157.py> <out.mp4>   40 saves, 12 pictures per save, 24 per second (20 s)
#                                               python long_video.py long <npz of extract_long_157.py> <out.mp4>     2,000 saves, 2 pictures per save, 30 per second (133 s)
# A model gives one field every 0.2 time units. The pictures between two saves are for display only: both saves are moved along with the flow (velocity from the vorticity)
# to the time in between and averaged. Saves themselves are shown unchanged. No error is computed from these pictures.
import sys, numpy as np, subprocess, cv2
from PIL import Image, ImageDraw, ImageFont
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1); MODE, src, out = sys.argv[1:4]; LAST = int(sys.argv[4]) if len(sys.argv) > 4 else 10**9
z = np.load(src); Fo = lambda s: ImageFont.truetype("/usr/share/texmf/fonts/opentype/public/lm/lmroman10-regular.otf", s)
R = [["truth", "edmd", "twoscale", "esn", "local_a", "local_b"], ["truth", "fno", "fno128", "fno128two", "diffusion", "unet"]]
N = {"truth": "True flow", "edmd": "EDMD", "twoscale": "Two-scale EDMD", "local_a": "Local EDMD", "local_b": "Local EDMD, carried vorticity", "esn": "Reservoir computer", "fno": "FNO, 64 grid", "fno128": "FNO, 128 grid", "fno128two": "FNO, 128 grid, two saves", "diffusion": "Diffusion model", "unet": "U-Net"}
MS = R[0] + R[1][1:]; dt = .2
if MODE == "forecast": W = {m: z["w_" + m][:, ::2, ::2].astype(np.float32) for m in MS}; ok = {m: np.ones(41, bool) for m in MS}; sub, fps, lead0 = 12, 24, 0
else: W = {m: z[m] for m in MS}; ok = {m: z["ok_" + m] for m in MS}; sub, fps, lead0 = 2, 30, 1
n = min(len(W["truth"]), LAST); fld = (lambda m, t: W[m][t]) if MODE == "forecast" else (lambda m, t: W[m][t].astype(np.float32) * (40 / 255) - 20); c = 13.57; g, S, pad = 128, 296, 16
k = np.fft.fftfreq(g, 1 / g); kx, kz = k[None, :g // 2 + 1].copy(), k[:, None]; kx[0, -1] = 64; k2 = kx**2 + kz**2; k2[0, 0] = 1; gx, gz = np.meshgrid(np.arange(g, dtype=np.float32), np.arange(g, dtype=np.float32)); B = 24
def vel(w):                                                      # u, w in grid cells per save
    h = np.fft.rfft2(w); h[0, 0] = 0; s = dt * g / (2 * np.pi); return (np.fft.irfft2(1j * kz * h / k2, s=(g, g)) * s).astype(np.float32), (np.fft.irfft2(-1j * kx * h / k2, s=(g, g)) * s).astype(np.float32)
wrap = lambda a: cv2.copyMakeBorder(a, B, B, B, B, cv2.BORDER_WRAP); look = lambda a, x, y: cv2.remap(wrap(a), np.mod(x, g) + B, np.mod(y, g) + B, cv2.INTER_CUBIC)
def move(w, v, f, K=2):                                          # w carried for the fraction f of a save by the velocity v (K midpoint steps)
    x, y, h = gx, gz, f / K
    for _ in range(K): a, b = x - h / 2 * look(v[0], x, y), y - h / 2 * look(v[1], x, y); x, y = x - h * look(v[0], a, b), y - h * look(v[1], a, b)
    return look(w, x, y)
def between(w, w1, v, v1, f):                                    # each save is moved with the mean velocity over its own part of the interval
    p, q = f / 2, (1 + f) / 2; return (1 - f) * move(w, [(1 - p) * a + p * b for a, b in zip(v, v1)], f) + f * move(w1, [(1 - q) * a + q * b for a, b in zip(v, v1)], f - 1)
# check on the true flow: the save between two saves that are 0.4 apart is found with 3% error, against 12% for a plain average (the videos use saves 0.2 apart)
a = np.linspace(0, 1, 256); lut = np.zeros((256, 1, 3), np.uint8); lut[:, 0, 0] = np.clip(2 * a, 0, 1) * 255; lut[:, 0, 2] = np.clip(2 - 2 * a, 0, 1) * 255; lut[:, 0, 1] = np.minimum(np.clip(2 * a, 0, 1), np.clip(2 - 2 * a, 0, 1)) * 255
def paint(w):
    q = cv2.resize(wrap(w), None, fx=S / g, fy=S / g, interpolation=cv2.INTER_CUBIC); b = round(B * S / g); q = q[b:b + S, b:b + S]
    q = np.clip((q / c + 1) * 127.5, 0, 255).round().astype(np.uint8)[::-1]; return cv2.LUT(cv2.merge([q, q, q]), lut)
im = Image.new("RGB", (S, S), "#e4e3df"); d = ImageDraw.Draw(im); [d.text((S / 2, S / 2 + y), t, font=Fo(24), fill="#52514e", anchor="mm") for t, y in (("forecast grew", -16), ("without bound", 16))]; gone = np.array(im)
w0 = 6 * (S + pad) + pad; w0 += w0 % 2; top, rh = 46, S + 50; hgt = top + 2 * rh + 44; hgt += hgt % 2; im = Image.new("RGB", (w0, hgt), "white"); d = ImageDraw.Draw(im); P = {}
for r, ms in enumerate(R):
    for j, m in enumerate(ms): x, y = pad + j * (S + pad), top + r * rh; P.setdefault(m, []).append((x, y)); d.text((x + S / 2, y - 14), N[m], font=Fo(21), fill="black", anchor="ms"); d.rectangle([x - 1, y - 1, x + S, y + S], outline="#8a8984")
base = np.array(im); first = {m: (np.where(~ok[m])[0][0] if (~ok[m]).any() else 10**9) for m in MS}; print({m: int(v) for m, v in first.items() if v < 10**9}, flush=True)
def model(m, t):                                                 # the pictures of model m from save t up to, not including, save t+1
    if t >= first[m]: return [gone] * (sub if t < n - 1 else 1)
    w = fld(m, t); L = [paint(w)]
    if t == n - 1: return L
    if t + 1 >= first[m]: return L * sub
    w1 = fld(m, t + 1); v, v1 = vel(w), vel(w1)
    for s in range(1, sub): f = s / sub; L.append(paint(between(w, w1, v, v1, f)))
    return L
p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w0}x{hgt}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "19" if MODE == "forecast" else "25", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
with ThreadPoolExecutor(2) as ex:
    for t in range(n):
        L = dict(zip(MS, ex.map(lambda m: model(m, t), MS)))
        for s in range(len(L["truth"])):
            fr = base.copy()
            for m in MS:
                for x, y in P[m]: fr[y:y + S, x:x + S] = L[m][s]
            i = Image.fromarray(fr); ImageDraw.Draw(i).text((w0 / 2, hgt - 16), f"time {(t + lead0 + s / sub) * dt:.1f} after the start of the forecast", font=Fo(27), fill="black", anchor="ms"); b = i.tobytes(); p.stdin.write(b)
            for _ in range(fps if (t == 0 and s == 0) or t == n - 1 else 0): p.stdin.write(b)
p.stdin.close(); assert p.wait() == 0
