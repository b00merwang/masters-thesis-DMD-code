# Vorticity video of the flow, 401 saves of training run 1 at 20 per second: python flow_video.py flow_run1.bin
import sys, numpy as np, subprocess, cv2
from PIL import Image, ImageDraw, ImageFont
W=np.memmap(sys.argv[1],"<f4","r",shape=(401,256,256)); c=13.567
F=lambda s,i=False: ImageFont.truetype("/usr/share/texmf/fonts/opentype/public/lm/lmroman10-"+("italic" if i else "regular")+".otf",s)
G=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",26)
a=np.linspace(0,1,256); lut=np.zeros((256,1,3),np.uint8); lut[:,0,0]=np.clip(2*a,0,1)*255; lut[:,0,2]=np.clip(2-2*a,0,1)*255; lut[:,0,1]=np.minimum(np.clip(2*a,0,1),np.clip(2-2*a,0,1))*255
S=880; X,Y=70,50; im=Image.new("RGB",(1080,1080),"white"); d=ImageDraw.Draw(im); d.rectangle([X-2,Y-2,X+S+1,Y+S+1],outline="black",width=2)
for v,t in ((0,"0"),(.5,"π"),(1,"2π")):
    d.text((X+v*S,Y+S+10),t,font=G,fill="black",anchor="mt"); d.text((X-12,Y+S-v*S),t,font=G,fill="black",anchor="rm")
d.text((X+S*.25,Y+S+10),"x",font=F(32,True),fill="black",anchor="mt"); d.text((X-14,Y+S*.75),"z",font=F(32,True),fill="black",anchor="rm")
bx=X+S+25; bar=cv2.LUT(np.repeat(np.repeat(np.linspace(255,0,500).round().astype(np.uint8)[:,None,None],26,1),3,2),lut.repeat(1,1)) ; base0=np.array(im); by=Y+190; base0[by:by+500,bx:bx+26]=bar
im=Image.fromarray(base0); d=ImageDraw.Draw(im); d.rectangle([bx-1,by-1,bx+26,by+500],outline="black")
for v in(-10,-5,0,5,10): d.text((bx+34,by+250-v/c*250),str(v).replace("-","–"),font=F(24),fill="black",anchor="lm")
d.text((bx+20,by-16),"ω",font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf",30),fill="black",anchor="mb"); base=np.array(im)
p=subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24","-s","1080x1080","-r","20","-i","-","-c:v","libx264","-crf","17","-preset","medium","-pix_fmt","yuv420p","-movflags","+faststart","kolmogorov_flow_vorticity.mp4"],stdin=subprocess.PIPE)
for j in range(401):
    w=np.vstack([W[j],W[j][:1]]); w=np.hstack([w,w[:,:1]])
    M=np.float32([[S/256,0,0],[0,S/256,0]]); g=cv2.warpAffine(w,M,(S,S),flags=cv2.INTER_CUBIC|0,borderMode=cv2.BORDER_REPLICATE)
    q=np.clip((g/c+1)*127.5,0,255).round().astype(np.uint8)[::-1]; fr=base.copy(); fr[Y:Y+S,X:X+S]=cv2.LUT(cv2.merge([q,q,q]),lut)
    i=Image.fromarray(fr); ImageDraw.Draw(i).text((X+S/2,Y+S+62),f"time {j*.2:.1f}",font=F(38),fill="black",anchor="mt"); p.stdin.write(i.tobytes())
p.stdin.close(); p.wait()
