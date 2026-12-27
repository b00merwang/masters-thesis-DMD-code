# Videos of the common test (Code 157e): python compare_video.py <npz of extract_157.py> <output folder>
# forecast_comparison.mp4: the true flow and the ten forecasts from one start point, 40 saves (5 per second); free_runs.mp4: long runs of the ten models, first 200 saves
import sys, numpy as np, subprocess, cv2
from PIL import Image, ImageDraw, ImageFont
z=np.load(sys.argv[1]); O=sys.argv[2]; LM="/usr/share/texmf/fonts/opentype/public/lm/lmroman10-regular.otf"; F=lambda s: ImageFont.truetype(LM,s)
R=[["truth","edmd","twoscale","esn","local_a","local_b"],["truth","fno","fno128","fno128two","diffusion","unet"]]
N={"truth":"True flow","edmd":"EDMD","twoscale":"Two-scale EDMD","local_a":"Local EDMD","local_b":"Local EDMD, carried vorticity","esn":"Reservoir computer","fno":"FNO, 64 grid","fno128":"FNO, 128 grid","fno128two":"FNO, 128 grid, two saves","diffusion":"Diffusion model","unet":"U-Net"}
a=np.linspace(0,1,256); lut=np.zeros((256,1,3),np.uint8); lut[:,0,0]=np.clip(2*a,0,1)*255; lut[:,0,2]=np.clip(2-2*a,0,1)*255; lut[:,0,1]=np.minimum(np.clip(2*a,0,1),np.clip(2-2*a,0,1))*255
c=float(np.percentile(np.abs(z["w_truth"].astype(np.float32)),99.5)); S=296; g=16
def video(name,rows,W,n,fps,label):
    w=len(rows[0])*(S+g)+g; w+=w%2; top,rh=46,S+50; hgt=top+len(rows)*rh+44; hgt+=hgt%2
    im=Image.new("RGB",(w,hgt),"white"); d=ImageDraw.Draw(im); P=[]
    for r,ms in enumerate(rows):
        for j,m in enumerate(ms):
            x,y=g+j*(S+g),top+r*rh; P.append((m,x,y)); d.text((x+S/2,y-10),N[m],font=F(21),fill="black",anchor="ms"); d.rectangle([x-1,y-1,x+S,y+S],outline="#8a8984")
    base=np.array(im); p=subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24","-s",f"{w}x{hgt}","-r",str(fps),"-i","-","-c:v","libx264","-crf","16","-preset","medium","-pix_fmt","yuv420p","-movflags","+faststart",f"{O}/{name}.mp4"],stdin=subprocess.PIPE)
    for t in range(n):
        fr=base.copy()
        for m,x,y in P:
            f=np.nan_to_num(W[m][t].astype(np.float32),posinf=6e4,neginf=-6e4); q=np.clip((np.clip(f/c,-1,1)+1)*127.5,0,255); q=cv2.resize(q,(S,S),interpolation=cv2.INTER_LINEAR).round().astype(np.uint8)[::-1]
            fr[y:y+S,x:x+S]=cv2.LUT(cv2.merge([q,q,q]),lut)
        i=Image.fromarray(fr); ImageDraw.Draw(i).text((w/2,hgt-14),label(t),font=F(27),fill="black",anchor="mb"); b=i.tobytes(); p.stdin.write(b)
        for _ in range(fps if t in (0,n-1) else 0): p.stdin.write(b)                                   # first and last picture stay for a second
    p.stdin.close(); assert p.wait()==0
video("forecast_comparison",R,{m:z["w_"+m] for r in R for m in r},41,5,lambda t:f"lead time {t*.2:.1f}")
FR=[r[1:] for r in R]; W={m:z["freew_"+m] for r in FR for m in r}; n=min(len(v) for v in W.values())
video("free_runs",FR,W,n,10,lambda t:f"time {(t+1)*.2:.1f} after the start")
