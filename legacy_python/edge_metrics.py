"""Sample native-pixel edge spread via contrast / normal gradient peak.
Inspired by edge-width NR blur literature; not a CPBD implementation.
"""
import cv2,numpy as np

def widths(tile):
    g=cv2.GaussianBlur(tile.astype(np.float32),(0,0),.65)
    dx=cv2.Sobel(g,cv2.CV_32F,1,0,ksize=3)/8
    dy=cv2.Sobel(g,cv2.CV_32F,0,1,ksize=3)/8
    mag=cv2.magnitude(dx,dy); h,w=g.shape
    if min(h,w)<28:return []
    mask=(mag>=max(1.8,float(np.percentile(mag,85))))
    mask[:10]=mask[-10:]=False; mask[:,:10]=mask[:,-10:]=False
    yy,xx=np.nonzero(mask)
    if not len(xx):return []
    # Strong edge candidates; spatial grid avoids repeatedly sampling one pixel.
    idx=np.argsort(mag[yy,xx])[-256:][::-1]; picked=[];cells=set()
    for i in idx:
        x,y=int(xx[i]),int(yy[i]); key=(x//8,y//8)
        if key in cells:continue
        cells.add(key);picked.append((x,y))
        if len(picked)>=24:break
    if not picked:return []
    xy=np.array(picked,np.float32);x,y=xy.T;ix=x.astype(int);iy=y.astype(int)
    m=mag[iy,ix];nx=dx[iy,ix]/m;ny=dy[iy,ix]/m
    t=np.arange(-9,10,dtype=np.float32)
    profiles=cv2.remap(g,(x[:,None]+nx[:,None]*t).astype(np.float32),(y[:,None]+ny[:,None]*t).astype(np.float32),cv2.INTER_LINEAR)
    d=np.diff(profiles,axis=1);contrast=profiles[:,-2:].mean(1)-profiles[:,:2].mean(1)
    peak=d[:,6:12].max(1)
    # A monotonic step with enough contrast is informative; random texture or
    # reversed edges are not. Width is an effective spread proxy in pixels.
    ok=(contrast>=16)&(peak>=1.8)&(np.sum(np.maximum(-d,0),axis=1)<=.22*contrast)&(peak>=.75*d.max(1))
    return (contrast[ok]/peak[ok]).tolist()

def summary(values):
    if not values:return {'count':0}
    return {'count':len(values),'p25':round(float(np.percentile(values,25)),3),'median':round(float(np.median(values)),3)}
