"""Local portrait focus triage, with conservative eye-level classification."""
from pathlib import Path
from dataclasses import dataclass, asdict, field
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import csv, math, os, queue, shutil, threading, json, sys, statistics, time, copy as copylib
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import pro_features as pro
import local_vision as vision
import quality_policy as quality
import focus_engine as focus
import edge_metrics as edges
import numpy as np
from PIL import Image, ImageOps, ImageTk, ImageDraw

BASE=Path(getattr(sys,'_MEIPASS',Path(__file__).resolve().parent))
APP_DATA=Path(os.environ.get('LOCALAPPDATA',str(Path.home()/'.local/share')))/'PortraitFocus'
EVIDENCE_VERSION=5
MODEL=BASE/'models'/'face_landmarker.task'
RAW={'.nef','.nrw','.dng','.cr2','.cr3','.arw','.raf','.rw2'}
EXTS=RAW|{'.jpg','.jpeg','.png','.tif','.tiff','.webp','.bmp'}
OUT='_portrait_focus_results'
DEFAULT_LOW=3.0
DEFAULT_HIGH=10.0
COL={'SHARP':'#18864b','BLUR':'#c43e38','REVIEW':'#ad770d','ERROR':'#777777'}
# MediaPipe anatomical eye contours; index order starts at an eye corner.
EYES={'right':(33,133,159,145,158,153,160,144), 'left':(362,263,386,374,385,380,387,373)}

@dataclass
class Eye:
    side:str; box:tuple; score:float|None; width:float; blink:float|None; reason:str=''
@dataclass
class Result:
    file:str; status:str='REVIEW'; score:float|None=None; reason:str=''; faces:int=0
    eyes:list=field(default_factory=list); boxes:list=field(default_factory=list)
    captured:str=''; fingerprint:int|None=None; group:str=''; best:str=''; manual:str=''; decode:str='Full RAW'
    regions:list=field(default_factory=list); mode:str='Eyes'; manual_region:bool=False
    native:list=field(default_factory=list); background:list=field(default_factory=list)
    scan_seconds:float=0.0; cache_hit:bool=False
    meta:dict=field(default_factory=dict); pixels:dict=field(default_factory=dict); flags:list=field(default_factory=list)
    timings:dict=field(default_factory=dict); evidence_version:int=0; learned:str=''; adaptive:bool=True; blink_review:bool=True; blink_reject:bool=False; learning_apply:bool=False
    scene:dict=field(default_factory=dict)
    @property
    def final(self): return self.manual or self.status

def read_native(path):
    if path.suffix.lower() in RAW:
        import rawpy
        with path.open('rb') as f, rawpy.imread(f) as r:
            return r.postprocess(use_camera_wb=True, half_size=False, output_bps=16, median_filter_passes=0)
    with Image.open(path) as im:
        return np.array(ImageOps.exif_transpose(im).convert('RGB'))

def display_rgb(native):
    return np.right_shift(native,8).astype(np.uint8) if native.dtype==np.uint16 else native

def read_image(path):
    return display_rgb(read_native(path))

def gray_float(crop):
    g=cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY).astype(np.float32)
    return g/257.0 if crop.dtype==np.uint16 else g

def captured(path):
    try:
        with Image.open(path) as im:
            e=im.getexif(); sub=e.get_ifd(34665)
            t=sub.get(36867) or e.get(36867) or e.get(306)
            if t:return datetime.strptime(str(t).strip('\x00 '),'%Y:%m:%d %H:%M:%S').isoformat()
    except Exception: pass
    return ''

def clip(box,w,h):
    x,y,X,Y=box
    return (max(0,min(w,int(math.floor(x)))),max(0,min(h,int(math.floor(y)))),max(0,min(w,int(math.ceil(X)))),max(0,min(h,int(math.ceil(Y)))))

def resized(rgb,limit):
    h,w=rgb.shape[:2]; s=min(1.,limit/max(h,w))
    return cv2.resize(rgb,(max(1,round(w*s)),max(1,round(h*s))),interpolation=cv2.INTER_AREA) if s<1 else rgb

def measure_eye(rgb,points,side,blink=None):
    h,w=rgb.shape[:2]; p=np.asarray(points)[list(EYES[side])]
    if not np.isfinite(p).all():return Eye(side,(0,0,0,0),None,0,blink,"Invalid landmarks")
    ew=float(np.linalg.norm(p[0]-p[1])); aperture=float(np.linalg.norm(p[2]-p[3])/max(ew,1))
    x,y=p.min(axis=0); X,Y=p.max(axis=0)
    box=clip((x-.10*ew,y-.16*ew,X+.10*ew,Y+.16*ew),w,h)
    def invalid(reason):return Eye(side,box,None,round(ew,1),blink,reason)
    if not np.isfinite(p).all():return invalid('Invalid landmarks')
    if ew<48:return invalid('Eye too small (<48 pixels)')
    if min(x,y)<0 or X>=w or Y>=h:return invalid('Eye outside image')
    if (blink is not None and blink>=.65) or aperture<.10:return invalid('Possible closed/occluded eye')
    x,y,X,Y=box; crop=rgb[y:Y,x:X]
    if min(crop.shape[:2])<12:return invalid('Eye crop too small')
    scale=64/ew
    g=cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY)
    g=cv2.resize(g,(max(12,round(g.shape[1]*scale)),max(12,round(g.shape[0]*scale))),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    if float(g.std())<10:return invalid('Low contrast / texture')
    if np.mean((g<=3)|(g>=252))>.35:return invalid('Exposure clipping')
    # Mild denoising to reduce high-ISO noise influence; standardized eye width.
    g=cv2.GaussianBlur(g.astype(np.float32),(3,3),.6)
    lap=cv2.Laplacian(g,cv2.CV_32F,ksize=1)[2:-2,2:-2]
    return Eye(side,box,round(float(lap.var()),2),round(ew,1),blink)

def classify_eyes(eyes,faces,low=DEFAULT_LOW,high=DEFAULT_HIGH):
    """Focus-only estimate. Keep blink / missing evidence separate from focus."""
    by_face={}
    valid=[]
    warnings=[]
    for e in eyes:
        key=e.side.rsplit(' ',1)[0] if e.side.startswith('Face ') else 'Face 1'
        if e.score is not None and math.isfinite(e.score) and e.score>=0:
            by_face.setdefault(key,[]).append(e.score);valid.append(e.score)
        elif e.reason:
            warnings.append(e.reason)
    face_scores=[max(v) for v in by_face.values()]
    coverage=len(face_scores)
    info=f'{coverage}/{faces} faces measurable; {len(valid)} eyes scored'
    if warnings:info+='; flags: '+', '.join(dict.fromkeys(warnings))
    if not valid:return 'REVIEW',None,'No reliable eye evidence; '+info
    score=round(statistics.median(face_scores),2)
    if len(valid)>=2 and max(valid)<low:
        return 'BLUR',score,'All measured eyes below blur cutoff; '+info
    if score>=high and min(face_scores)>=low and coverage>=max(1,math.ceil(faces/2)):
        return 'SHARP',score,'Typical best-eye score above sharp cutoff; '+info
    return 'REVIEW',score,'Borderline, mixed focus or limited evidence; '+info

def reclassify(r,low,high):
    if r.status!='ERROR':
        low,high=pro.profile_cutoffs(r.meta,low,high) if r.adaptive else (low,high)
        r.status,r.score,r.reason=classify_event(r,low,high)
        if not r.manual_region and r.scene.get('engine')==9:
            r.flags=pro.evidence_flags(r)
            focus.decide(r,low,high)
            return
        if not r.manual_region:
            refine_native(r,low)
            if r.native: calibrated_policy(r,low,high)
            r.flags=pro.evidence_flags(r)
            if r.flags:r.reason+='; '+'; '.join(r.flags)
            if r.faces==1 and r.mode=='Eyes' and any(x.startswith('Likely both eyes closed') for x in r.flags):
                if r.blink_reject:r.status='BLUR';r.reason+='; optional closed-eye rejection (not focus blur)'
                elif r.blink_review and r.status=='SHARP':r.status='REVIEW';r.reason+='; blink guard'
            if r.status=='SHARP' and any(x.startswith('Possible missed focus') for x in r.flags):r.status='REVIEW';r.reason+='; missed focus guard'
            if r.learned:
                r.reason+='; Personal suggestion: '+r.learned
                # Opt-in auto-KEEP only when independent subject evidence agrees; never auto-reject from learning.
                if r.learning_apply and r.status=='REVIEW' and r.learned=='SHARP' and not r.flags and r.faces and any(e.score is not None and e.score>=low for e in r.eyes) and any(m.get('score',0) is not None and m['score']>=1.13 and m.get('tiles',0)>=2 for m in r.native):r.status='SHARP';r.reason+='; personalized KEEP with focus evidence'
            scene_guard(r,low)
            if r.scene.get('engine')==9:focus.decide(r,low,high)
            elif r.scene.get('ai_mode'):quality.decide(r,low,high)
            else:vision.guard(r)

def overlap(a,b):
    x,y,X,Y=a; u,v,U,V=b
    inter=max(0,min(X,U)-max(x,u))*max(0,min(Y,V)-max(y,v))
    return inter/max(1,(X-x)*(Y-y)+(U-u)*(V-v)-inter)

def unique_faces(candidates):
    out=[]
    for c in sorted(candidates,key=lambda c:c[0],reverse=True):
        if not any(overlap(c[1],old[1])>.55 for old in out):out.append(c)
    return out

def region_measure(rgb,box,label,percentile=70,edge_spread=False):
    """Native-pixel edge steepness, only on textured tiles. Not an eye-score."""
    x,y,X,Y=clip(box,rgb.shape[1],rgb.shape[0]); crop=rgb[y:Y,x:X]
    out={'label':label,'box':[x,y,X,Y],'score':None,'tiles':0,'reason':''}
    if min(crop.shape[:2])<48:out['reason']='Region too small';return out
    g=gray_float(crop)
    h,w=g.shape; tile= min(128,h,w); step=max(tile,round(max(h,w)/12))
    vals=[]; widths=[]; edge_tiles=[]
    # Sample local tiles at native resolution, avoid resizing or sharpening.
    for cy in range(tile//2,h-tile//2+1,step):
        for cx in range(tile//2,w-tile//2+1,step):
            t=g[cy-tile//2:cy-tile//2+tile,cx-tile//2:cx-tile//2+tile]
            if t.std()<9 or np.mean((t<4)|(t>251))>.45:continue
            a=cv2.GaussianBlur(t,(0,0),.8); b=cv2.GaussianBlur(t,(0,0),2.0)
            def grad(z):return cv2.magnitude(cv2.Sobel(z,cv2.CV_32F,1,0,ksize=3),cv2.Sobel(z,cv2.CV_32F,0,1,ksize=3))
            ga,gb=grad(a)[3:-3,3:-3],grad(b)[3:-3,3:-3]
            if float(np.percentile(gb,90))<9:continue
            mask=gb>=max(9.,float(np.percentile(gb,85)))
            if mask.sum()<25:continue
            vals.append(float(np.mean(ga[mask])/max(1.,np.mean(gb[mask]))))
            if edge_spread:edge_tiles.append((cy,cx))
    out['tiles']=len(vals)
    if edge_spread:
        for j in np.linspace(0,len(edge_tiles)-1,min(16,len(edge_tiles))).astype(int) if edge_tiles else []:
            cy,cx=edge_tiles[j];widths.extend(edges.widths(g[cy-tile//2:cy-tile//2+tile,cx-tile//2:cx-tile//2+tile]))
        out['edge']=edges.summary(widths)
    if vals:out['score']=round(float(np.percentile(vals,percentile)),3)
    else:out['reason']='No reliable textured edges'
    return out

def region_state(m):
    if not m or m['score'] is None:return 'REVIEW'
    if m['score']>=1.55 and m['tiles']>=2:return 'SHARP'
    if m['score']<=1.14 and m['tiles']>=2:return 'BLUR'
    return 'REVIEW'

def classify_event(r,low,high):
    state,score,info=classify_eyes(r.eyes,r.faces,low,high)
    if r.manual_region:
        m=r.regions[0];return region_state(m),m['score'],'Manual subject area; '+str(m['tiles'])+' textured tiles; independent edge score'
    if not r.faces:
        if not r.regions:return state,score,info
        m=r.regions[0]; st=region_state(m)
        # Center is only a composition guess: never auto-reject on this basis.
        if m['label']=='Center candidate' and st=='BLUR':st='REVIEW'
        return st,m['score'],m['label']+'; '+str(m['tiles'])+' textured tiles; '+('subject not verified; check framing' if m['label']=='Center candidate' else 'detected object/person; check framing')
    by={}
    for e in r.eyes:
        if e.score is not None:by.setdefault(e.side.rsplit(' ',1)[0],[]).append(e.score)
    vals=[max(v) for v in by.values()]
    widths=[e.width for e in r.eyes if e.score is not None]
    small_group=r.faces>=3 and bool(widths) and statistics.median(widths)<=90
    if small_group and len(vals)>=max(2,math.ceil(r.faces*.7)) and vals and min(vals)>=low and statistics.median(vals)>=max(low,high*.5):
        return 'SHARP',score,'Group: relaxed eye cutoff; '+info
    if r.faces==1 and len(vals)==1 and sum(len(v) for v in by.values())==1 and vals[0]>=low and r.regions and region_state(r.regions[0])=='SHARP':
        return 'SHARP',score,'Single visible eye + sharp face detail; '+info
    # Small faces: accept detail only if eye evidence is not contradictory.
    if r.faces>=3 and state=='REVIEW' and (not vals or min(vals)>=low) and (not widths or small_group):
        good={k for k,v in by.items() if max(v)>=max(low,high*.5)}
        for m in r.regions:
            if region_state(m)=='SHARP':good.add(m['label'].removesuffix(' detail'))
        if len(good)>=math.ceil(r.faces*.8) and (vals or len(good)==r.faces):
            return 'SHARP',score,'Group face detail / eye evidence; small eyes not fully verified; '+info
    # If all eye evidence is missing, sharp face detail is useful but not proof of eye focus.
    if state=='REVIEW' and not vals and r.regions and all(region_state(m)=='SHARP' for m in r.regions):
        return 'REVIEW',score,'Face detail sharp; eyes unverified; '+info
    return state,score,info

def add_native_evidence(r,pixels):
    """Native-resolution face/detail scores and outside-subject comparison.
    Outside samples are composition clues, not a depth or focus-distance map.
    """
    h,w=pixels.shape[:2]
    if not r.boxes:return
    r.native=[]
    for i,b in enumerate(r.boxes):
        m=next((m for m in r.regions if list(m.get('box',[]))==list(b) and 'edge' in m),None)
        if m is None:m=region_measure(pixels,b,f'Subject {i+1}',edge_spread=True)
        r.native.append(dict(m,label=f'Subject {i+1}'))
    # 4x4 coverage, excluding cells touching any detected subject.
    r.background=[]
    for iy in range(4):
        for ix in range(4):
            b=(ix*w//4,iy*h//4,(ix+1)*w//4,(iy+1)*h//4)
            if any(min(b[2],q[2])>max(b[0],q[0]) and min(b[3],q[3])>max(b[1],q[1]) for q in r.boxes):continue
            r.background.append(region_measure(pixels,b,'Outside subject'))

def global_focus(pixels):
    h,w=pixels.shape[:2]
    return [region_measure(pixels,(x*w//4,y*h//4,(x+1)*w//4,(y+1)*h//4),'Full-frame cell',percentile=100,edge_spread=True) for y in range(4) for x in range(4)]

def refine_native(r,low):
    if not r.native:return
    st=[region_state(m) for m in r.native]
    outside=[m for m in r.background if region_state(m)=='SHARP']
    if all(x=='BLUR' for x in st) and outside:
        r.reason+='; subject soft, sharper detail outside subject (possible missed focus)'
        # Only change a REVIEW when corroborated by valid low eye measurements
        # or an actual detected object. Never reject a center-only guess.
        eyes=[e.score for e in r.eyes if e.score is not None]
        detected=not r.faces and r.regions and r.regions[0]['label'].startswith('Detected ')
        if r.status=='REVIEW' and (detected or (eyes and max(eyes)<low)):
            r.status='BLUR'
        elif r.status=='SHARP':r.status='REVIEW'
    elif r.status=='REVIEW' and all(x=='SHARP' for x in st):
        r.reason+='; native subject detail sharp (eyes / intended focus not confirmed)'

def calibrated_policy(r,low,high):
    """Tentative D3400 event rules fitted to a small manually labelled session.
    No filename-based classification. Unverified subject regions stay conservative.
    """
    valid=[m for m in r.native if m.get('score') is not None and m.get('tiles',0)>=2]
    if not valid:return
    native=statistics.median(m['score'] for m in valid)
    outside=[m['score'] for m in r.background if m.get('score') is not None and m.get('tiles',0)>=4]
    bg=statistics.median(outside) if outside else None
    eyes=[e.score for e in r.eyes if e.score is not None]
    def decision(status,reason):
        r.status=status;r.reason+='; v6: '+reason
    if r.mode=='Single eye' and len(eyes)==1:
        if eyes[0]<=min(1.25,low*.45) and native<=1.10:
            decision('BLUR','very low visible-eye and face detail; possible missed focus' if bg is not None and bg>native+.07 else 'very low visible-eye and face detail')
        elif eyes[0]>=max(low,high*.30) and native>=1.13 and (bg is None or bg<=native+.07):
            decision('SHARP','visible eye and face detail acceptable for side portrait')
    elif r.mode=='Eyes' and r.faces==2 and r.status=='REVIEW' and len(eyes)>=2:
        by={}
        for e in r.eyes:
            if e.score is not None:by.setdefault(e.side.rsplit(' ',1)[0],[]).append(e.score)
        if len(by)==2 and min(map(max,by.values()))>=max(low,high*.60) and native>=1.10 and (bg is None or bg<=native+.15):
            decision('SHARP','both faces have acceptable best-eye evidence')
    elif r.mode=='Subject' and not r.faces and r.regions:
        m=r.regions[0]
        if not m.get('label','').startswith('Detected '):return
        # Detection may describe a person holding a scroll rather than the scroll.
        # Low native score alone is never enough to discard a faceless shot.
        if r.status=='BLUR':decision('REVIEW','detected subject may not be intended focus; avoid automatic reject')
        if native>=1.13 and m.get('tiles',0)>=12 and (bg is None or bg<=native+.04):
            decision('SHARP','acceptable textured subject detail; intended focus not guaranteed')


def import_labels(path,results):
    """Explicit session import: exact relative filename AND capture timestamp.
    Return matched decisions without overwriting already manual choices.
    """
    with open(path,encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    mapping={}
    for row in rows:
        key=(row['file'].replace('\\','/'),row['captured'])
        status={'KEEP':'SHARP','REJECT':'BLUR','UNSURE':'REVIEW','SHARP':'SHARP','BLUR':'BLUR','REVIEW':'REVIEW'}.get(row['decision'].strip().upper())
        if not key[1] or not status:continue
        if key in mapping and mapping[key]!=status:raise ValueError('Conflicting labels: '+key[0])
        mapping[key]=status
    return [(r,mapping[(r.file.replace('\\','/'),r.captured)]) for r in results if r.status!='ERROR' and not r.manual and (r.file.replace('\\','/'),r.captured) in mapping]

def focus_overlay(native,limit=1000):
    """Relative edge-detail overlay; unmeasurable patches remain neutral."""
    h,w=native.shape[:2]; rgb=resized(display_rgb(native),limit).copy(); oh,ow=rgb.shape[:2]
    tint=rgb.copy()
    for y in range(0,h,256):
        for x in range(0,w,256):
            X,Y=min(w,x+256),min(h,y+256)
            if min(X-x,Y-y)<48:continue
            # one region with native-scale edge evidence, no downsample
            m=region_measure(native,(x,y,X,Y),'tile'); v=m['score']
            if v is None:continue
            color=(46,200,95) if v>=1.55 else (220,70,60) if v<=1.14 else (235,190,50)
            a,b,A,B=int(x*ow/w),int(y*oh/h),int(X*ow/w),int(Y*oh/h)
            tint[b:B,a:A]=color
    return cv2.addWeighted(rgb,.68,tint,.32,0)

CACHE_VERSION='v5-16bit-native-1'
def load_cache(root):
    try:
        d=json.loads((root/OUT/'scan_cache_v5.json').read_text(encoding='utf-8'))
        return d if d.get('version')==CACHE_VERSION else {'version':CACHE_VERSION,'items':{}}
    except (OSError,ValueError,AttributeError):return {'version':CACHE_VERSION,'items':{}}

def save_cache(root,cache):
    d=root/OUT;d.mkdir(exist_ok=True);p=d/'scan_cache_v5.json';tmp=d/'scan_cache_v5.tmp'
    tmp.write_text(json.dumps(cache,allow_nan=False),encoding='utf-8');os.replace(tmp,p)

def file_key(p,gpu):
    st=p.stat();return [st.st_size,st.st_mtime_ns,bool(gpu)]

def cached_result(cache,rel,key):
    entry=cache['items'].get(rel)
    if not entry or entry['key']!=key:return None
    try:
        d=dict(entry['result']);d['eyes']=[Eye(**e) for e in d['eyes']];return Result(**d)
    except (TypeError,KeyError,ValueError):return None

def remember_result(cache,r,key):
    if r.status!='ERROR':cache['items'][r.file]={'key':key,'result':asdict(r)}


def hash_image(rgb):
    g=cv2.cvtColor(cv2.resize(rgb,(9,8),interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2GRAY)
    return int(''.join('1' if v else '0' for v in (g[:,1:]>g[:,:-1]).ravel()),2)

class Detector:
    def __init__(self,gpu=False):
        import mediapipe as mp
        if not MODEL.exists():raise RuntimeError('Face model missing. Run Install_CPU.bat or Install_GPU.bat.')
        self.mp=mp; v=mp.tasks.vision
        self.face=v.FaceLandmarker.create_from_options(v.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),running_mode=v.RunningMode.IMAGE,num_faces=8,min_face_detection_confidence=.65,min_face_presence_confidence=.65,min_tracking_confidence=.5,output_face_blendshapes=True))
        self.scene_enabled=True; self.person=None; self.device='CPU face landmarks'; self.warning=''; self.gpu=gpu; self.objects=[]
        if gpu:
            try:
                import torch
                from ultralytics import YOLO
                if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
                weight=BASE/'models'/'yolov8n.pt'
                if not weight.exists():raise RuntimeError('Person model missing; run Install_GPU.bat')
                self.person=YOLO(str(weight))
                self.device+=' + '+torch.cuda.get_device_name(0)+' scene detection'
            except Exception as e:self.warning=f'GPU fallback unavailable: {e}. Face CPU mode continues.'
    def close(self):self.face.close()
    def detect_region(self,rgb,offset=(0,0)):
        small=resized(rgb,1600); h,w=rgb.shape[:2]
        result=self.face.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,data=np.ascontiguousarray(small)))
        out=[]
        for i,landmarks in enumerate(result.face_landmarks):
            p=np.array([(lm.x*w+offset[0],lm.y*h+offset[1]) for lm in landmarks],dtype=float)
            if len(p)<468 or not np.isfinite(p).all():continue
            b={c.category_name:float(c.score) for c in result.face_blendshapes[i]} if i<len(result.face_blendshapes) else {}
            out.append((p,b))
        return out
    def detect(self,rgb):
        self.objects=[]
        found=self.detect_region(rgb)
        # Scene proposals are needed even when background faces are detected.
        h,w=rgb.shape[:2]
        if self.person is not None:
            small=resized(rgb,1600); sh,sw=small.shape[:2]
            try:
                pred=self.person.predict(cv2.cvtColor(small,cv2.COLOR_RGB2BGR),device=0,conf=.35,imgsz=960,verbose=False)[0]
                for b,cls,conf in zip(pred.boxes.xyxy.cpu().numpy(),pred.boxes.cls.cpu().numpy(),pred.boxes.conf.cpu().numpy()):
                    x,y,X,Y=clip((b[0]*w/sw,b[1]*h/sh,b[2]*w/sw,b[3]*h/sh),w,h)
                    if min(X-x,Y-y)<48:continue
                    self.objects.append(((x,y,X,Y),str(pred.names[int(cls)]),float(conf)))
                people,_,_=scene_candidates([],self.objects,w,h)
                for (x,y,X,Y),_,_ in people:
                    boxes=[clip((*p.min(axis=0),*p.max(axis=0)),w,h) for p,_ in found]
                    if any(inside_face(b,(x,y,X,Y)) for b in boxes):continue
                    if len(found)>=24:break
                    # Upper body crop gives the face model more pixels in wide scenes.
                    top=y+max(48,round((Y-y)*.65))
                    found.extend(self.detect_region(rgb[y:top,x:X],(x,y)))
            except Exception as e:
                self.warning=f'GPU inference failed: {e}. CPU face detection remains active.'
                self.person=None
        # A wide scene with no reliable full-image face detection gets overlapping
        # crops. Cropping enlarges the detection input, not the actual eye detail.
        if not found:
            for y,Y in ((0,round(h*.65)),(round(h*.35),h)):
                for x,X in ((0,round(w*.65)),(round(w*.35),w)):
                    found.extend(self.detect_region(rgb[y:Y,x:X],(x,y)))
        return found

def box_area(b):
    return max(0,b[2]-b[0])*max(0,b[3]-b[1])

def inside_face(face,person):
    x,y,X,Y=face; u,v,U,V=person
    cx,cy=(x+X)/2,(y+Y)/2
    return u<=cx<=U and v<=cy<=V and cy<=v+.68*(V-v)

def scene_candidates(faces,objects,w,h):
    """Keep comparable people, and look for a larger person with no matched face.
    Geometry is a cue, never proof of photographer intent or focus distance.
    """
    people=[o for o in objects if o[1]=='person' and box_area(o[0])>=.012*w*h]
    people.sort(key=lambda o:box_area(o[0]),reverse=True)
    if people:
        largest=box_area(people[0][0]); people=[o for o in people if box_area(o[0])>=.30*largest][:8]
    matched=[o for o in people if any(inside_face(c[1],o[0]) for c in faces)]
    missing=[o for o in people if o not in matched]
    foreground=[]
    if missing:
        largest_matched=max((box_area(o[0]) for o in matched),default=0)
        foreground=[o for o in missing if box_area(o[0])>=.12*w*h and (not faces or (largest_matched and box_area(o[0])>=1.7*largest_matched))]
        # If no detected person matches the faces, a large unmatched body is ambiguous.
        if faces and not matched:foreground=[o for o in missing if box_area(o[0])>=.20*w*h]
    return people,missing,foreground

def scene_guard(r,low):
    if not r.scene:return  # legacy unit-level policy; live scans always record context
    kind=r.scene.get('kind'); eyes=[e.score for e in r.eyes if e.score is not None]
    # Missing or unverified subject must not cause automatic reject or learning promotion.
    if kind in ('ambiguous','unverified'):
        r.status='REVIEW';r.reason+='; subject coverage uncertain — check intended subject'
    elif kind in ('foreground','object'):
        # A prominent face-less foreground candidate has its own measurements. Do not
        # interpret background eyes or texture as evidence about the main subject.
        valid=[m for m in r.regions if m.get('score') is not None and m.get('tiles',0)>=4]
        if valid and max(m['score'] for m in valid)>=1.55:
            r.score=max(m['score'] for m in valid);r.status='SHARP';r.reason+='; strong candidate detail; intended subject unverified'
        else:
            r.status='REVIEW';r.reason+='; foreground detail insufficient; background eyes cannot reject'
    elif kind=='people' and r.status=='BLUR':
        reliable=[m for m in r.native if m.get('score') is not None and m.get('tiles',0)>=2]
        # Only a close, unambiguous single face with independent supporting detail
        # may be auto-rejected for focus. Group or distant low eye scores go to review.
        close=r.faces==1 and r.scene.get('face_fraction',0)>=.035 and not r.scene.get('missing_people')
        blink=bool(r.blink_reject and any(x.startswith('Likely both eyes closed') for x in r.flags))
        confirmed=close and len(eyes)>=2 and max(eyes)<min(low,2.) and reliable and all(m['score']<=1.12 for m in reliable)
        if not (confirmed or (close and blink)):
            r.status='REVIEW';r.reason+='; low eye score alone cannot reject this composition'
    if r.status=='SHARP' and kind=='people' and r.scene.get('missing_people'):
        r.status='REVIEW';r.reason+='; some prominent people have no verified face'

def analyze_pixels(rgb,rel,detector,low,high,native=None):
    r=Result(rel,fingerprint=hash_image(rgb)); h,w=rgb.shape[:2]
    pixels=rgb if native is None else native
    faces=detector.detect(rgb)
    candidates=[]
    for p,b in faces:
        box=clip((*p.min(axis=0),*p.max(axis=0)),w,h)
        x,y,X,Y=box; area=(X-x)*(Y-y)
        if min(X-x,Y-y)<35:continue
        candidates.append((area,box,p,b))
    candidates=unique_faces(candidates)
    if getattr(detector,'scene_enabled',False):
        objects=getattr(detector,'objects',[])
        people,missing,foreground=scene_candidates(candidates,objects,w,h)
        r.scene={'kind':'people','people_boxes':[list(o[0]) for o in people], 'missing_people':len(missing),'face_fraction':max((c[0]/(w*h) for c in candidates),default=0.),'other_faces':[]}
        prominent_objects=[o for o in objects if o[1] in ('book','handbag','backpack') and box_area(o[0])>=.045*w*h and box_area(o[0])>=2.5*max((c[0] for c in candidates),default=1)]
        if candidates and not foreground and prominent_objects:
            # A large prop could be intended or incidental. Inspect it, but do not
            # auto-select it over comparably important people.
            r.scene['kind']='ambiguous'
            r.mode='Subject';r.scene['other_faces']=[list(c[1]) for c in candidates]
            r.boxes=[o[0] for o in prominent_objects[:3]]+[c[1] for c in candidates[:8]]
            r.regions=[region_measure(pixels,o[0],f'Prominent {o[1]} candidate {i}') for i,o in enumerate(prominent_objects[:3],1)]
            r.regions.extend(region_measure(pixels,c[1],f'Face {i} candidate') for i,c in enumerate(candidates[:8],1))
            if native is not None:add_native_evidence(r,pixels)
            reclassify(r,low,high);return r
        if foreground and candidates:
            r.scene['kind']='foreground';r.scene['other_faces']=[list(c[1]) for c in candidates]
            r.mode='Subject';r.boxes=[o[0] for o in foreground];r.regions=[]
            for i,(box,_,_) in enumerate(foreground,1):
                x,y,X,Y=box; bw,bh=X-x,Y-y
                inner=clip((x+.12*bw,y+.15*bh,X-.12*bw,Y-.12*bh),w,h)
                r.regions.append(region_measure(pixels,inner,f'Foreground person {i} detail'))
                for ob,label,conf in objects:
                    if label not in ('book','handbag','backpack','tie'):continue
                    cx,cy=(ob[0]+ob[2])/2,(ob[1]+ob[3])/2
                    if x<=cx<=X and y<=cy<=Y and box_area(ob)>=.01*w*h:
                        r.regions.append(region_measure(pixels,ob,f'Foreground {label} candidate'))
            if native is not None:add_native_evidence(r,pixels)
            reclassify(r,low,high);return r
        if missing and candidates:r.scene['kind']='ambiguous'
        if not candidates and people:
            r.scene['kind']='ambiguous' if len(people)>1 else ('foreground' if box_area(people[0][0])>=.25*w*h else 'unverified')
            r.mode='Subject';r.boxes=[o[0] for o in people];r.regions=[region_measure(pixels,o[0],f'Detected person {i}') for i,o in enumerate(people,1)]
            if native is not None:add_native_evidence(r,pixels)
            reclassify(r,low,high);return r
        if not candidates:
            r.scene['kind']='unverified'
            # A single prominent detected prop may be useful for faceless detail
            # photography. An unrecognized/center-only scene still requires review.
            if not people and prominent_objects and len(prominent_objects)==1:
                box,label,_=prominent_objects[0];r.scene['kind']='object';r.mode='Subject';r.boxes=[box];r.regions=[region_measure(pixels,box,'Detected '+label)]
                if native is not None:add_native_evidence(r,pixels)
                reclassify(r,low,high);return r
    if not candidates:
        objects=getattr(detector,'objects',[])
        def priority(obj):
            (x,y,X,Y),_,conf=obj; dist=math.hypot((x+X)/2/w-.5,(y+Y)/2/h-.5)
            return conf*math.sqrt((X-x)*(Y-y)/(w*h))/(.25+dist)
        if objects:
            box,label,_=max(objects,key=priority); label='Detected '+label
        else:
            box=(int(w*.22),int(h*.22),int(w*.78),int(h*.78));label='Center candidate'
        r.mode='Subject';r.boxes=[box];r.regions=[region_measure(pixels,box,label)]
        if native is not None: add_native_evidence(r,pixels)
        reclassify(r,low,high);return r
    candidates=unique_faces(candidates); main=candidates[0][0]
    # Ignore small incidental/background faces; similarly sized faces must all pass.
    if r.scene:
        retained=[c for c in candidates if c[0]>=.35*main or any(inside_face(c[1],o[0]) for o in people)]
        r.scene['other_faces']=[list(c[1]) for c in candidates if not any(c is x for x in retained)]
        if not people and r.scene['face_fraction']<.035:r.scene['kind']='ambiguous'
        candidates=retained
    else:candidates=[c for c in candidates if c[0]>=.35*main]
    r.faces=len(candidates);r.mode='Group' if r.faces>=3 else 'Eyes'
    for i,(_,box,p,b) in enumerate(candidates,1):
        r.boxes.append(box)
        eyes=[measure_eye(rgb,p,side,b.get('eyeBlink'+side.title())) for side in ('right','left')]
        for e in eyes:e.side=f'Face {i} {e.side}'
        r.eyes.extend(eyes)
        if r.scene or not all(e.score is not None for e in eyes):
            r.regions.append(region_measure(pixels,box,f'Face {i} detail',edge_spread=True))
    if r.faces==1 and sum(e.score is not None for e in r.eyes)==1:r.mode='Single eye'
    if native is not None: add_native_evidence(r,pixels)
    reclassify(r,low,high)
    return r

def group_bursts(results):
    for r in results:r.group=r.best=''
    ordered=sorted((r for r in results if r.captured and r.fingerprint is not None),key=lambda r:(r.captured,r.file))
    groups=[]
    for r in ordered:
        if groups:
            prev=groups[-1][-1]; first=groups[-1][0]
            dt=(datetime.fromisoformat(r.captured)-datetime.fromisoformat(prev.captured)).total_seconds()
            span=(datetime.fromisoformat(r.captured)-datetime.fromisoformat(first.captured)).total_seconds()
            if Path(r.file).parent==Path(prev.file).parent and 0<=dt<=3 and span<=8 and (r.fingerprint^prev.fingerprint).bit_count()<=8 and (r.fingerprint^first.fingerprint).bit_count()<=10:
                groups[-1].append(r);continue
        groups.append([r])
    n=0
    for group in groups:
        if len(group)<2:continue
        n+=1
        for r in group:r.group=f'B{n:03}'
        eligible=[r for r in group if r.final=='SHARP' and r.score is not None]
        if eligible and len({r.mode for r in eligible})==1:max(eligible,key=lambda r:r.score).best='Suggested best'

def image_paths(root,recursive):
    return sorted((p for p in (root.rglob('*') if recursive else root.iterdir()) if p.is_file() and p.suffix.lower() in EXTS and OUT not in p.relative_to(root).parts and '_subject_blur_results' not in p.relative_to(root).parts),key=lambda p:str(p).lower())

def write_results(root,results,low,high,copy=False,progress=None,cancel=None,destination=None,xmp=False,scan_performance=None):
    group_bursts(results)
    out=(Path(destination) if destination else root/OUT)/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    def safe(v):return "'"+v if isinstance(v,str) and v.startswith(('=','+','-','@','\t','\r')) else v
    columns=['file','auto_status','final_status','score','faces','eyes','reason','captured','burst_group','best','decode','mode','regions','native_evidence','outside_evidence','scan_seconds','cache_hit','metadata','pixel_features','flags','manual_decision','personal_suggestion','stage_seconds','scene_context']
    with (out/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f);wr.writerow(columns)
        for r in results:wr.writerow([safe(v) for v in (r.file,r.status,r.final,r.score,r.faces,json.dumps([asdict(e) for e in r.eyes]),r.reason,r.captured,r.group,r.best,r.decode,r.mode,json.dumps(r.regions),json.dumps(r.native),json.dumps(r.background),r.scan_seconds,r.cache_hit,json.dumps(r.meta),json.dumps(r.pixels),json.dumps(r.flags),r.manual,r.learned,json.dumps(r.timings),json.dumps(r.scene))])
    (out/'quality_summary.json').write_text(json.dumps(focus.summary(results),indent=2),encoding='utf-8')
    (out/'settings.json').write_text(json.dumps({'blur_below':low,'sharp_at':high,'raw_mode':'Full RAW 16-bit rendering; 8-bit AI and legacy eye score','score_policy':'v9 subject-level evidence fusion and native edge spread; provisional thresholds','note':'Heuristic focus candidate flags, not ground truth'},indent=2),encoding='utf-8')
    if scan_performance is not None:
        (out/'performance.json').write_text(json.dumps(scan_performance,indent=2),encoding='utf-8')
    failures=[]
    if copy:
        candidates=[r for r in results if r.final!='ERROR' and (copy!='keep' or r.final=='SHARP')]
        sidecar_errors=[];total=len(candidates); copied=0; processed=0; copied_bytes=0; exported=[]; t0=time.perf_counter()
        for r in candidates:
            if cancel is not None and cancel.is_set():break
            if progress:progress(processed,total,copied,len(failures),r.file,copied_bytes)
            dest=out/r.final/r.file; partial=dest.with_name(dest.name+'.partial')
            try:
                dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(root/r.file,partial)
                size=partial.stat().st_size
                partial.replace(dest)
                copied+=1;copied_bytes+=size;exported.append(r.file)
                if xmp and dest.suffix.lower() in RAW:
                    try:
                        source_sidecar=(root/r.file).with_suffix('.xmp'); target_sidecar=dest.with_suffix('.xmp')
                        if source_sidecar.exists():
                            # Existing edits preserved; do not overwrite a competing sidecar.
                            with source_sidecar.open('rb') as src,target_sidecar.open('xb') as dst:shutil.copyfileobj(src,dst)
                        else:pro.write_xmp(target_sidecar,r.final)
                    except OSError as e:sidecar_errors.append(f'{r.file}: {e}')
            except OSError as e:
                failures.append(f'{r.file}: {e}')
                try:partial.unlink(missing_ok=True)
                except OSError:pass
            processed+=1
            if progress:progress(processed,total,copied,len(failures),'',copied_bytes)
        if failures:(out/'copy_errors.txt').write_text('\n'.join(failures),encoding='utf-8')
        (out/'export_report.json').write_text(json.dumps({'mode':copy,'planned':total,'processed':processed,'copied':copied,'failed':len(failures),'not_processed':total-processed,'cancelled':processed<total and cancel is not None and cancel.is_set(),'copied_bytes':copied_bytes,'elapsed_seconds':round(time.perf_counter()-t0,2),'exported_files':exported,'xmp_requested':xmp,'sidecar_errors':sidecar_errors},indent=2),encoding='utf-8')
    return out,failures

class App:
    def __init__(self,w):
        self.w=w;w.title('Portrait Focus v9.0 | Event culling');w.geometry('1500x900');w.minsize(940,640)
        self.root=None;self.results=[];self.q=queue.Queue();self.stop=threading.Event();self.busy=False;self.output=None;self.scan_performance=None;self.preview_token=0;self.preview_pool=ThreadPoolExecutor(max_workers=1);self.preview_job=None;self.cache=None;self.preview_cache=None;self.export_dialog=None;self.export_cancel=threading.Event();w.protocol("WM_DELETE_WINDOW",self.close)
        self.ai_mode=tk.StringVar(value=os.environ.get('PF_AI_MODE','Smart Hybrid'));self.folder=tk.StringVar();self.scan_limit=tk.StringVar(value='All');self.low=tk.StringVar(value=str(DEFAULT_LOW));self.high=tk.StringVar(value=str(DEFAULT_HIGH));self.gpu=tk.BooleanVar(value=os.environ.get("PF_GPU_AVAILABLE","1")=="1");self.rec=tk.BooleanVar(value=True);self.filt=tk.StringVar(value='ALL');self.msg=tk.StringVar(value='Select a folder of NEF files. Original files are read-only.');self.count=tk.StringVar();self.view=tk.StringVar(value='Full photo');self.resume=tk.BooleanVar(value=True);self.workers=tk.StringVar(value='6');self.adaptive=tk.BooleanVar(value=True);self.pixel_gpu=tk.BooleanVar(value=False);self.blink_guard=tk.BooleanVar(value=True);self.blink_reject=tk.BooleanVar(value=False);self.learning_apply=tk.BooleanVar(value=False);self.xmp=tk.BooleanVar(value=False);self.dark=tk.BooleanVar(value=True);self.learning=pro.Learning(APP_DATA/'learning.json');self.dest=None;self.benchmark_stop=threading.Event();self.benchmark_running=False;self.extra_pool=ThreadPoolExecutor(max_workers=3);self.style=ttk.Style(w);self.theme()
        top=ttk.Frame(w,padding=12);top.pack(fill='both',expand=True)
        ttk.Label(top,text='Portrait Focus  /  v9.0',font=('Segoe UI',22,'bold')).pack(anchor='w');ttk.Label(top,text='01  Choose folder    →    02  Scan    →    03  Review    →    04  Export for Android').pack(anchor='w',pady=(0,10))
        row=ttk.Frame(top);row.pack(fill='x');ttk.Label(row,text='Photo folder').pack(side='left');ttk.Entry(row,textvariable=self.folder).pack(side='left',fill='x',expand=True,padx=8);ttk.Button(row,text='Browse',command=self.browse).pack(side='left')
        row=ttk.Frame(top);row.pack(fill='x',pady=8)
        self.startbtn=ttk.Button(row,text='Start scan',command=self.start);self.startbtn.pack(side='left');self.stopbtn=ttk.Button(row,text='Stop',command=self.stop.set,state='disabled');self.stopbtn.pack(side='left',padx=5)
        ttk.Checkbutton(row,text='Reuse previous scan',variable=self.resume).pack(side='left',padx=8)
        ttk.Combobox(row,textvariable=self.ai_mode,values=vision.MODES,state='readonly',width=14).pack(side='left',padx=4);ttk.Button(row,text='Gallery',command=self.gallery).pack(side='left',padx=5);ttk.Button(row,text='Compare',command=self.compare).pack(side='left',padx=5);ttk.Button(row,text='Advanced settings',command=self.advanced).pack(side='right');ttk.Button(row,text='Benchmark',command=self.run_benchmark).pack(side='right',padx=5);ttk.Checkbutton(row,text='Dark',variable=self.dark,command=self.theme).pack(side='right',padx=5)
        self.applybtn=ttk.Button(row,text='Apply settings',command=self.apply_thresholds);self.applybtn.pack(side='right',padx=5)
        self.bar=ttk.Progressbar(top);self.bar.pack(fill='x',pady=4);ttk.Label(top,textvariable=self.msg,wraplength=1120).pack(anchor='w')
        row=ttk.Frame(top);row.pack(fill='x',pady=7);ttk.Label(row,textvariable=self.count,font=('Segoe UI',10,'bold')).pack(side='left');ttk.Label(row,text='Filter').pack(side='right');c=ttk.Combobox(row,textvariable=self.filt,values=['ALL','KEEP','REJECT','REVIEW','ERROR','BEST','MISSED FOCUS','MOTION','CLOSED EYES','PERSONAL'],state='readonly',width=17);c.pack(side='right',padx=8);c.bind('<<ComboboxSelected>>',lambda e:self.refresh());ttk.Combobox(row,textvariable=self.scan_limit,values=['All','10','25','50','100'],width=5,state='readonly').pack(side='right',padx=6);ttk.Label(row,text='Scan limit').pack(side='right')
        pane=ttk.Panedwindow(top,orient='horizontal');pane.pack(fill='both',expand=True);left=ttk.Frame(pane);right=ttk.Frame(pane,padding=8);pane.add(left,weight=3);pane.add(right,weight=3)
        cols=('file','status','score','mode','faces','burst');self.tree=ttk.Treeview(left,columns=cols,show='headings',selectmode='browse')
        for name,width in zip(cols,(205,80,65,90,48,75)):
            self.tree.heading(name,text=name.title());self.tree.column(name,width=width,minwidth=40)
        for k,v in COL.items():self.tree.tag_configure(k,foreground=v)
        sb=ttk.Scrollbar(left,command=self.tree.yview);self.tree.configure(yscrollcommand=sb.set);sb.pack(side='right',fill='y');self.tree.pack(fill='both',expand=True);self.tree.bind('<<TreeviewSelect>>',self.preview);self.theme()
        row=ttk.Frame(right);row.pack(fill='x');self.viewbox=ttk.Combobox(row,textvariable=self.view,values=['Full photo'],state='readonly');self.viewbox.pack(side='left',fill='x',expand=True);self.viewbox.bind('<<ComboboxSelected>>',lambda e:self.preview())
        self.pic=ttk.Label(right,text='Select a photo to inspect.',anchor='center');self.pic.pack(fill='both',expand=True);self.pic.bind('<ButtonPress-1>',self.roi_start);self.pic.bind('<ButtonRelease-1>',self.roi_end);self.detail=ttk.Label(right,wraplength=530,justify='left');self.detail.pack(fill='x',pady=5)
        row=ttk.Frame(top);row.pack(fill='x',pady=6);ttk.Label(row,text='Manual decision:').pack(side='left')
        for s in ('SHARP','REVIEW','BLUR','AUTO'):ttk.Button(row,text={'SHARP':'Keep [3]','REVIEW':'Review [2]','BLUR':'Reject [1]','AUTO':'Auto [0]'}[s],command=lambda s=s:self.override(s)).pack(side='left',padx=3)
        self.exportbtn=ttk.Button(row,text='Export CSV / copy…',command=self.export,state='disabled');self.exportbtn.pack(side='right');self.keepbtn=ttk.Button(row,text='Export for Android',command=self.export_keep);self.keepbtn.pack(side='right',padx=4);self.openbtn=ttk.Button(row,text='Open results',command=self.open_results,state='disabled');self.openbtn.pack(side='right',padx=5)
        ttk.Label(top,text='Keys: 1 Reject, 2 Review, 3 Keep, 0 Auto, ←/→ navigate. Drag on Full photo to select subject. Detail map is a texture estimate. No deletion.',foreground='#8893a5').pack(anchor='w');self.w.after(100,self.poll);self.refresh()
        for key,decision in [('1','BLUR'),('2','REVIEW'),('3','SHARP'),('0','AUTO')]:w.bind('<Key-'+key+'>',lambda e,d=decision:self.hotkey(e,d))
        w.bind('<Left>',lambda e:self.nav_key(e,-1));w.bind('<Right>',lambda e:self.nav_key(e,1))
    def theme(self):
        dark=self.dark.get(); bg='#171b22' if dark else '#f0f2f5'; panel='#222934' if dark else '#ffffff';fg='#e4eaf2' if dark else '#202630'; self.w.configure(bg=bg)
        s=self.style;s.theme_use('clam');s.configure('.',background=bg,foreground=fg,font=('Segoe UI',10));s.configure('TButton',background=panel,foreground=fg,padding=6);s.map('TButton',background=[('active','#375575'),('disabled',bg)],foreground=[('disabled','#7f8995')]);s.configure('TEntry',fieldbackground=panel,foreground=fg,insertcolor=fg);s.configure('TCombobox',fieldbackground=panel,foreground=fg,arrowcolor=fg);s.map('TCombobox',fieldbackground=[('readonly',panel)],foreground=[('readonly',fg)]);s.configure('Treeview',background=panel,fieldbackground=panel,foreground=fg,rowheight=27);s.configure('Treeview.Heading',background=bg,foreground=fg);s.map('Treeview',background=[('selected','#365778')],foreground=[('selected','#fff')]);s.configure('TProgressbar',background='#39b88b',troughcolor=panel);self.w.option_add('*TCombobox*Listbox.background',panel);self.w.option_add('*TCombobox*Listbox.foreground',fg)
        if hasattr(self,'tree'):
            for k,v in ({'SHARP':'#6cdb9e','BLUR':'#ff9595','REVIEW':'#f3ce7a','ERROR':'#aab4c2'} if dark else COL).items():self.tree.tag_configure(k,foreground=v)
    def advanced(self):
        if self.busy:return
        d=tk.Toplevel(self.w);d.title('Advanced settings');d.transient(self.w);f=ttk.Frame(d,padding=18);f.pack(fill='both',expand=True)
        for text,var in [('Include subfolders',self.rec),('RTX scene / subject detection',self.gpu),('CUDA native pixel samples',self.pixel_gpu),('Adaptive lens profile',self.adaptive),('Flag closed eyes for review',self.blink_guard),('Reject likely closed eyes (single frontal face only)',self.blink_reject),('Write optional XMP on exported RAW copies',self.xmp)]:ttk.Checkbutton(f,text=text,variable=var).pack(anchor='w',pady=3)
        row=ttk.Frame(f);row.pack(fill='x',pady=5);ttk.Label(row,text='RAW workers').pack(side='left');ttk.Combobox(row,textvariable=self.workers,values=['1','2','4','6','8'],state='readonly',width=5).pack(side='right')
        for text,var in [('Blur below',self.low),('Sharp at',self.high)]:
            row=ttk.Frame(f);row.pack(fill='x',pady=3);ttk.Label(row,text=text).pack(side='left');ttk.Entry(row,textvariable=var,width=8).pack(side='right')
        def preset(lo,hi):self.low.set(str(lo));self.high.set(str(hi))
        row=ttk.Frame(f);row.pack(fill='x',pady=5)
        for name,lo,hi in [('Relaxed',2,7),('Balanced',3,10),('Strict',5,18)]:ttk.Button(row,text=name,command=lambda lo=lo,hi=hi:preset(lo,hi)).pack(side='left')
        ttk.Label(f,text='Learning labels: '+str(len(self.learning.rows))+' (suggestions only; manual decisions always win)',wraplength=420).pack(anchor='w',pady=6)
        ttk.Button(f,text='Import manual calibration CSV',command=self.import_manual).pack(fill='x')
        def reset():
            if messagebox.askyesno('Learning','Erase saved learning examples? Manual photo decisions remain in session cache.',parent=d):
                try:self.learning.rows.clear();self.learning.save();messagebox.showinfo('Learning','Examples cleared.',parent=d)
                except Exception as e:messagebox.showerror('Learning',str(e),parent=d)
        ttk.Button(f,text='Reset personal learning',command=reset).pack(fill='x',pady=4)
        ttk.Label(f,text='Worker/GPU changes apply on next scan. Lens and blink settings apply via Apply settings.',wraplength=420).pack(anchor='w',pady=5)
        ttk.Button(f,text='Done',command=d.destroy).pack(anchor='e');d.grab_set()
    def learn_record(self,r):
        try:
            self.learning.record(pro.photo_key(self.root,r),r)
            for a in self.results:
                if a.status=='ERROR':continue
                try:a.learned=self.learning.suggest(pro.photo_key(self.root,a),a) or '';reclassify(a,*self.scan_thresholds)
                except OSError:continue
        except Exception as e:self.msg.set('Learning save failed: '+str(e))
    def gallery(self):
        if self.busy or not self.results:return
        d=tk.Toplevel(self.w);d.title('Photo gallery • current filter');d.geometry('1100x820');d.transient(self.w)
        indices=[int(i) for i in self.tree.get_children()];page=[0];token=[0];root=self.root; batch=20;results=self.results;images={}; thumbs={}; labels={}; q=queue.Queue();jobs=[]
        top=ttk.Frame(d,padding=8);top.pack(fill='x');label=ttk.Label(top);label.pack(side='left');frame=ttk.Frame(d,padding=8);frame.pack(fill='both',expand=True)
        def select(i):
            if self.results is results:
                if not self.tree.exists(str(i)):self.filt.set('ALL');self.refresh()
                self.tree.selection_set(str(i));self.tree.see(str(i));self.preview();d.destroy()
        def decide(i,status):
            if self.results is not results or self.busy:return
            r=results[i]
            if r.status=='ERROR':return
            r.manual=status;self.learn_record(r);self.persist(r);group_bursts(self.results);self.refresh();
            if i in labels:labels[i].configure(text=Path(r.file).name+'  '+{'SHARP':'KEEP','BLUR':'REJECT'}.get(r.final,r.final))
        def show():
            token[0]+=1;t=token[0]
            for job in jobs:job.cancel()
            jobs.clear();images.clear();labels.clear()
            for w in frame.winfo_children():w.destroy()
            label.configure(text=f'Page {page[0]+1} / {max(1,math.ceil(len(indices)/batch))}  •  {len(indices)} photos')
            for slot,i in enumerate(indices[page[0]*batch:(page[0]+1)*batch]):
                r=results[i];cell=ttk.Frame(frame,padding=4);cell.grid(row=slot//5,column=slot%5,sticky='nsew');frame.columnconfigure(slot%5,weight=1)
                pic=ttk.Label(cell,text='Loading…',anchor='center');pic.pack();pic.bind('<Button-1>',lambda e,i=i:select(i));labels[i]=ttk.Label(cell,text=Path(r.file).name+'  '+{'SHARP':'KEEP','BLUR':'REJECT'}.get(r.final,r.final),font=('Segoe UI',9));labels[i].pack()
                bar=ttk.Frame(cell);bar.pack();ttk.Button(bar,text='Keep',command=lambda i=i:decide(i,'SHARP')).pack(side='left');ttk.Button(bar,text='Review',command=lambda i=i:decide(i,'REVIEW')).pack(side='left');ttk.Button(bar,text='Reject',command=lambda i=i:decide(i,'BLUR')).pack(side='left')
                def task(i=i,pic=pic,t=t):
                    try:q.put((t,i,pic,pro.thumbnail(root/results[i].file),''))
                    except Exception as e:q.put((t,i,pic,None,str(e)))
                if i in thumbs:images[i]=ImageTk.PhotoImage(thumbs[i]);pic.configure(image=images[i],text='')
                else:jobs.append(self.extra_pool.submit(task))
        def move(n):page[0]=max(0,min(max(0,math.ceil(len(indices)/batch)-1),page[0]+n));show()
        ttk.Button(top,text='Previous',command=lambda:move(-1)).pack(side='right');ttk.Button(top,text='Next',command=lambda:move(1)).pack(side='right')
        def poll():
            if not d.winfo_exists():return
            try:
                while True:
                    t,i,pic,im,err=q.get_nowait()
                    if t!=token[0] or not pic.winfo_exists():continue
                    if im is None:pic.configure(text='Preview unavailable')
                    else:
                        if len(thumbs)>=100:thumbs.pop(next(iter(thumbs)))
                        thumbs[i]=im;images[i]=ImageTk.PhotoImage(im);pic.configure(image=images[i],text='')
            except queue.Empty:pass
            d.after(80,poll)
        d.grab_set();show();poll()
    def compare(self):
        if self.busy or not self.results:return
        r=self.selected();a=r if r else self.results[0];root=self.root;d=tk.Toplevel(self.w);d.title('Compare photos • full image or native subject crop');d.geometry('1200x750');d.transient(self.w);d.grab_set()
        choices=[r.file for r in self.results];by={r.file:r for r in self.results};other=next((r.file for r in self.results if r.group and r.group==a.group and r.file!=a.file),next((x for x in choices if x!=a.file),a.file));v1=tk.StringVar(value=a.file);v2=tk.StringVar(value=other);crop=tk.BooleanVar(value=True);q=queue.Queue();token=[0];pics=[];labels=[];images={};jobs=[]
        top=ttk.Frame(d,padding=8);top.pack(fill='x');ttk.Checkbutton(top,text='Native subject crop',variable=crop,command=lambda:show()).pack(side='left');ttk.Label(top,text='Each photo is measured independently; compare similar composition.').pack(side='left',padx=6)
        frame=ttk.Frame(d);frame.pack(fill='both',expand=True)
        for j,v in enumerate((v1,v2)):
            cell=ttk.Frame(frame,padding=8);cell.grid(row=0,column=j,sticky='nsew');frame.columnconfigure(j,weight=1);frame.rowconfigure(0,weight=1)
            c=ttk.Combobox(cell,textvariable=v,values=choices,state='readonly');c.pack(fill='x');c.bind('<<ComboboxSelected>>',lambda e:show());pic=ttk.Label(cell,text='Loading…',anchor='center');pic.pack(fill='both',expand=True);pics.append(pic);l=ttk.Label(cell,wraplength=500);l.pack(fill='x');labels.append(l)
        def show():
            token[0]+=1;t=token[0];usecrop=crop.get()
            for job in jobs:job.cancel()
            jobs.clear()
            for j,name in enumerate((v1.get(),v2.get())):
                r=by[name];pics[j].configure(image='',text='Loading…');labels[j].configure(text=f'{r.final} • {r.mode} • score {r.score} • {r.best}')
                def job(j=j,r=r,t=t,usecrop=usecrop):
                    try:
                        if usecrop:
                            im=Image.fromarray(read_image(root/r.file));box=next((e.box for e in sorted(r.eyes,key=lambda e:e.score or -1,reverse=True) if e.score is not None),r.boxes[0] if r.boxes else None)
                            if box:
                                x,y,X,Y=box;cx=(x+X)//2;cy=(y+Y)//2;im=im.crop(clip((cx-240,cy-240,cx+240,cy+240),*im.size))
                            else:im.thumbnail((540,540))
                        else:im=pro.thumbnail(root/r.file,(540,540))
                        q.put((t,j,im,''))
                    except Exception as e:q.put((t,j,None,str(e)))
                jobs.append(self.extra_pool.submit(job))
        def poll():
            if not d.winfo_exists():return
            try:
                while True:
                    t,j,im,err=q.get_nowait()
                    if t!=token[0]:continue
                    if im is None:pics[j].configure(image='',text=err)
                    else:images[j]=ImageTk.PhotoImage(im);pics[j].configure(image=images[j],text='')
            except queue.Empty:pass
            d.after(80,poll)
        show();poll()
    def run_benchmark(self):
        if self.busy:return
        root=Path(self.folder.get())
        if not self.folder.get() or not root.is_dir():messagebox.showerror('Benchmark','Choose a photo folder first.');return
        paths=[p for p in image_paths(root,self.rec.get()) if p.suffix.lower() in RAW][:12]
        if not paths:messagebox.showerror('Benchmark','No RAW files found.');return
        if not messagebox.askyesno('Benchmark',f'Decode the same {len(paths)} RAW files with 1, 2, 4, 6 and 8 workers? This tests RAW decoding only (warm disk cache possible).'):return
        self.busy=True;self.benchmark_running=True;self.benchmark_stop.clear();self.startbtn.configure(state='disabled');self.stopbtn.configure(state='normal',command=self.benchmark_stop.set);self.msg.set('Benchmark running…')
        def job():
            try:
                report=pro.benchmark(paths,read_native,stop=self.benchmark_stop,notify=lambda r:self.q.put(('benchmark_row',r)))
                pixel={'available':False,'reason':'Cancelled'}
                if not self.benchmark_stop.is_set():
                    try:
                        native=read_native(paths[0]);h,w=native.shape[:2];tiles=pro.tiles_for(native,[(w//4,h//4,3*w//4,3*h//4)]);del native;pixel=pro.pixel_benchmark(tiles)
                    except Exception as e:pixel={'available':False,'reason':str(e)}
                out=root/OUT;out.mkdir(exist_ok=True);p=out/'benchmark_v7.json';p.write_text(json.dumps({'type':'RAW decode + separate pixel microbenchmark','sample':len(paths),'results':report,'pixel_benchmark':pixel},indent=2));self.q.put(('benchmark_done',report,str(p)))
            except Exception as e:self.q.put(('benchmark_done',[],str(e)))
        threading.Thread(target=job,daemon=True).start()
    def benchmark_finish(self,report,path):
        self.busy=False;self.benchmark_running=False;self.startbtn.configure(state='normal');self.stopbtn.configure(state='disabled',command=self.stop.set)
        complete=[r for r in report if r['errors']==0 and r['photos']==max(x['photos'] for x in report)] if report else []
        best=max(complete,key=lambda r:r['photos_per_second']) if complete else None
        self.msg.set('Benchmark finished: '+path)
        summary='\n'.join(f"{r['workers']} workers: {r['photos_per_second']:.2f} photos/s, {r['errors']} errors" for r in report)
        try:
            px=json.loads(Path(path).read_text())['pixel_benchmark']
            if px['available']:
                summary+=f"\n\nPixel microbenchmark: CPU {px['cpu_ms']} ms / CUDA {px['cuda_ms']} ms; recommended {px['recommended']}."
                if not self.benchmark_stop.is_set() and messagebox.askyesno('Pixel benchmark',summary+'\nApply recommended pixel backend?'):self.pixel_gpu.set(px['recommended']=='CUDA')
        except (OSError,KeyError,ValueError):pass
        if best and not self.benchmark_stop.is_set() and messagebox.askyesno('Benchmark',summary+f"\n\nUse {best['workers']} workers for next scan?\n{path}"):self.workers.set(str(best['workers']))
        elif not best:messagebox.showwarning('Benchmark',summary+'\n'+path)
    def close(self):
        if self.export_dialog is not None:
            self.cancel_export();return
        if self.busy:
            self.stop.set();self.benchmark_stop.set();self.msg.set('Stopping safely. Close again after scan/benchmark ends.');return
        self.stop.set();self.benchmark_stop.set();self.extra_pool.shutdown(wait=False,cancel_futures=True);self.preview_pool.shutdown(wait=False,cancel_futures=True);self.w.destroy()
    def browse(self):
        p=filedialog.askdirectory();
        if p:self.folder.set(p)
    def start(self):
        if self.busy:return
        root=Path(self.folder.get().strip().strip('"'))
        try:
            lo,hi=float(self.low.get()),float(self.high.get())
            if not (0<=lo<hi<1e5):raise ValueError()
        except ValueError:messagebox.showerror('Threshold','Use 0 <= blur < sharp.');return
        if not self.folder.get().strip() or not root.is_dir():messagebox.showerror('Folder','Choose a valid folder.');return
        self.root=root;self.results=[];self.preview_cache=None;self.cache=load_cache(root);self.reuse_requested=self.resume.get();self.scan_adaptive=self.adaptive.get();self.scan_pixel_gpu=self.pixel_gpu.get();self.scan_blink=self.blink_guard.get();self.scan_blink_reject=self.blink_reject.get();self.scan_learning_apply=self.learning_apply.get();self.scan_gpu=self.gpu.get();self.scan_ai_mode=self.ai_mode.get();self.scan_limit_value=None if self.scan_limit.get()=='All' else int(self.scan_limit.get());self.scan_thresholds=(lo,hi);self.busy=True;self.output=None;self.scan_performance=None;self.stop.clear();self.filt.set('ALL');self.refresh();self.preview_token+=1;self.pic.configure(image='',text='Select a photo.');self.detail.configure(text='');self.startbtn.configure(state='disabled');self.stopbtn.configure(state='normal');self.exportbtn.configure(state='disabled');self.openbtn.configure(state='disabled');self.bar.configure(value=0);self.msg.set('Loading local face model…')
        threading.Thread(target=self.worker,args=(root,self.rec.get(),self.gpu.get(),lo,hi,self.cache,int(self.workers.get())),daemon=True).start()
    def apply_thresholds(self):
        if self.busy or not self.results:return
        try:
            lo,hi=float(self.low.get()),float(self.high.get())
            if not (0<=lo<hi<1e5):raise ValueError()
        except ValueError:messagebox.showerror('Threshold','Use 0 <= blur < sharp.');return
        self.scan_thresholds=(lo,hi)
        for r in self.results:
            r.adaptive=self.adaptive.get();r.blink_review=self.blink_guard.get();r.blink_reject=self.blink_reject.get();r.learning_apply=self.learning_apply.get();reclassify(r,lo,hi)
        group_bursts(self.results);self.refresh();self.preview()
        self.msg.set('Thresholds applied without RAW decoding. Manual overrides preserved. Export to save.')
    def import_manual(self):
        if self.busy or not self.results:return
        p=filedialog.askopenfilename(filetypes=[('Calibration CSV','*.csv')])
        if not p:return
        try:
            matched=import_labels(p,self.results)
            if not matched:messagebox.showinfo('Calibration','No matching undecided files. Filename and capture time must match.');return
            if not messagebox.askyesno('Calibration',f'Apply {len(matched)} manual decisions to this session? Existing manual choices are preserved.'):return
            for r,status in matched:
                r.manual=status
                self.learn_record(r)
                remember_result(self.cache,r,file_key(self.root/r.file,self.scan_gpu))
            save_cache(self.root,self.cache);group_bursts(self.results);self.refresh();self.preview()
            self.output,_=write_results(self.root,self.results,*self.scan_thresholds,scan_performance=self.scan_performance);self.openbtn.configure(state='normal');self.msg.set(f'Imported {len(matched)} manual choices; CSV saved.')
        except Exception as e:messagebox.showerror('Calibration',str(e))
    def worker(self,root,rec,gpu,lo,hi,cache,workers=4):
        det=None;pending={};pool=None;start=time.perf_counter();vlm=vision.Vision()
        try:
            paths=image_paths(root,rec);available_photos=len(paths)
            limit=getattr(self,'scan_limit_value',None)
            if limit is not None:paths=paths[:limit]
            if not paths:raise RuntimeError('No supported photos found.')
            self.q.put(('setup',len(paths),'Cached / local AI',''));rs=[]
            # Bounded prefetch. Single detector owner, no simultaneous CUDA inference.
            pool=ThreadPoolExecutor(max_workers=workers)
            def timed_decode(p):
                t=time.perf_counter();pixels=read_native(p);return pixels,time.perf_counter()-t
            def schedule(i):
                p=paths[i];rel=str(p.relative_to(root))
                try:
                    key=file_key(p,gpu);r=cached_result(cache,rel,key)
                    if r is not None and r.evidence_version==EVIDENCE_VERSION and self.reuse_requested and r.pixels.get('requested_gpu')==self.scan_pixel_gpu and r.scene.get('ai_mode')==self.scan_ai_mode and r.scene.get('vlm',{}).get('state')!='unavailable':pending[i]=(key,r,None)
                    else:pending[i]=(key,r,pool.submit(timed_decode,p))
                except Exception as e:pending[i]=(None,Result(rel,'ERROR',reason=str(e)),None)
            for i in range(min(workers,len(paths))):schedule(i)
            for i,p in enumerate(paths):
                if self.stop.is_set():break
                rel=str(p.relative_to(root));t0=time.perf_counter()
                key,r,future=pending.pop(i)
                try:
                    if future is not None:
                        native,decode_elapsed=future.result();old=r
                        if det is None:det=Detector(gpu);self.q.put(('setup',len(paths),det.device,det.warning))
                        stage=time.perf_counter();r=analyze_pixels(display_rgb(native),rel,det,lo,hi,native=native);ai_elapsed=time.perf_counter()-stage
                        stage=time.perf_counter();r.meta=pro.metadata(p);meta_elapsed=time.perf_counter()-stage;stage=time.perf_counter();r.pixels=pro.pixel_features(pro.tiles_for(native,r.boxes),self.scan_pixel_gpu);r.timings={'decode':round(decode_elapsed,4),'legacy_detection_and_focus':round(ai_elapsed,4),'metadata':round(meta_elapsed,4),'native_pixel_samples':round(time.perf_counter()-stage,4)};r.pixels['requested_gpu']=self.scan_pixel_gpu;r.evidence_version=EVIDENCE_VERSION
                        if old is None:
                            entry=cache['items'].get(rel)
                            if entry and entry.get('key',[])[:2]==key[:2]:
                                try:old=cached_result(cache,rel,entry['key'])
                                except Exception:pass
                        if old is not None:
                            r.manual=old.manual
                            if old.manual_region and old.regions and old.regions[0].get('box'):
                                r.regions=[region_measure(native,old.regions[0]['box'],'Manual subject')];r.manual_region=True;r.mode='Manual region'
                        r.scene['ai_mode']=self.scan_ai_mode;r.scene['engine']=9
                        r.adaptive=self.scan_adaptive;r.blink_review=self.scan_blink;r.blink_reject=self.scan_blink_reject
                        # Compute preliminary evidence before calling VLM.
                        reclassify(r,lo,hi)
                        actual_low,actual_high=pro.profile_cutoffs(r.meta,lo,hi) if r.adaptive else (lo,hi)
                        stage=time.perf_counter()
                        prior=old.scene.get('vlm',{}) if old is not None and self.reuse_requested and old.evidence_version in (3,4,5) and old.scene.get('ai_mode')==self.scan_ai_mode else {}
                        if not r.manual_region and (focus.needs_vision(r,self.scan_ai_mode,actual_low,actual_high) or (self.scan_ai_mode!='Fast' and prior.get('state')=='ok')):
                            self.q.put(('ai_work',rel))
                            r.scene['vlm_called_this_scan']=prior.get('state')!='ok'
                            v=copylib.deepcopy(prior) if prior.get('state')=='ok' else vlm.inspect(display_rgb(native));r.scene['vlm']=v
                            if v.get('state')=='ok' and v.get('certain'):
                                v['measurements']=[region_measure(native,m['box'],f"AI region {j+1}: {m['label']}",edge_spread=True) for j,m in enumerate(v['regions'])]
                        r.timings['local_vision']=round(time.perf_counter()-stage,4)
                        if not r.manual_region and focus.classify(r,actual_low,actual_high)[0]=='REVIEW' and focus.face_evidence(r) is None and not any(e.score is not None and e.score>=actual_low for e in r.eyes):
                            tglobal=time.perf_counter();r.scene['global_focus']=global_focus(native);r.timings['global_focus']=round(time.perf_counter()-tglobal,4)
                        del native
                        r.adaptive=self.scan_adaptive;r.blink_review=self.scan_blink;r.blink_reject=self.scan_blink_reject;r.learning_apply=self.scan_learning_apply;reclassify(r,lo,hi)
                        r.captured=captured(p);r.decode='16-bit rendered RAW' if p.suffix.lower() in RAW else 'Standard image'
                        if file_key(p,gpu)!=key:raise RuntimeError('File changed during scan')
                        r.cache_hit=False;r.scan_seconds=round(time.perf_counter()-t0,3)
                        if r.manual:
                            try:self.learning.record(pro.photo_key(root,r),r)
                            except OSError:pass
                        r.learned=self.learning.suggest(pro.photo_key(root,r),r) or '';reclassify(r,lo,hi)
                        remember_result(cache,r,key)
                    elif r.status!='ERROR':
                        r.adaptive=self.scan_adaptive;r.blink_review=self.scan_blink;r.blink_reject=self.scan_blink_reject;r.learning_apply=self.scan_learning_apply;r.learned=self.learning.suggest(pro.photo_key(root,r),r) or '';reclassify(r,lo,hi);r.cache_hit=True;r.scan_seconds=round(time.perf_counter()-t0,3)
                except Exception as e:r=Result(rel,'ERROR',reason=f'{type(e).__name__}: {e}')
                finally:
                    # Release Future's RAW reference before enqueuing another decode.
                    future=None
                if i+workers<len(paths) and not self.stop.is_set():schedule(i+workers)
                if i%8==0:save_cache(root,cache)
                rs.append(r);self.q.put(('result',r,i+1,len(paths)))
            if pool is not None:pool.shutdown(wait=True,cancel_futures=True);pool=None
            if det is not None:
                warning=det.warning;det.close();det=None
            else:warning='Cached results reused.'
            save_cache(root,cache)
            out,fail=write_results(root,rs,lo,hi)
            elapsed=round(time.perf_counter()-start,2)
            scan_performance={'wall_seconds':elapsed,'photos':len(rs),'workers':workers,'gpu_pixel_backends':dict(Counter(r.pixels.get('backend','none') for r in rs if not r.cache_hit)),'stage_seconds_sum':{k:round(sum(r.timings.get(k,0) for r in rs if not r.cache_hit),3) for k in ('decode','legacy_detection_and_focus','metadata','native_pixel_samples','local_vision','global_focus')},'ai_mode':self.scan_ai_mode,'vlm_states':dict(Counter(r.scene.get('vlm',{}).get('state','not_requested') for r in rs)),'cache_hits':sum(r.cache_hit for r in rs),'note':'wall time includes processing and CSV; stage sums overlap across decode workers and must not be added as wall time'}
            scan_performance.update({'report_type':'scan','scan_folder':out.name,'requested_photos':len(paths),'available_photos':available_photos,'sample_limit':limit,'complete':len(rs)==available_photos,'sample_complete':len(rs)==len(paths),'vlm_calls_this_scan':focus.summary(rs)['vlm_calls_this_scan']})
            (out/'performance.json').write_text(json.dumps(scan_performance,indent=2),encoding='utf-8')
            self.q.put(('done',out,len(rs),len(paths),f'{elapsed:.1f}s wall time. '+warning,scan_performance))
        except Exception as e:self.q.put(('fatal',str(e)))
        finally:
            if pool is not None:pool.shutdown(wait=True,cancel_futures=True)
            if det is not None:det.close()
    def poll(self):
        try:
            for _ in range(100):
                ev=self.q.get_nowait();k=ev[0]
                if k=='setup':self.bar.configure(maximum=ev[1]);self.msg.set(ev[2]+' '+ev[3]);self.device=ev[2]
                elif k=='ai_work':self.msg.set('Local AI checking composition: '+ev[1])
                elif k=='result':
                    _,r,n,total=ev;self.results.append(r);self.add(r,len(self.results)-1);self.update_count();self.bar.configure(value=n);self.msg.set(f'{n}/{total} • {r.file} • {self.device}')
                elif k=='done':
                    _,self.output,n,total,warn,self.scan_performance=ev;self.busy=False;self.startbtn.configure(state='normal');self.stopbtn.configure(state='disabled');self.exportbtn.configure(state='normal');self.openbtn.configure(state='normal');self.refresh();self.msg.set(f'{n}/{total} selected photos scanned. '+(f"Sample of {self.scan_performance.get('available_photos',total)} total. " if self.scan_performance.get('sample_limit') else '')+'CSV saved. '+warn)
                elif k=='benchmark_done':self.benchmark_finish(ev[1],ev[2])
                elif k=='benchmark_row':self.msg.set(f'Benchmark: {ev[1]}')
                elif k=='fatal':self.busy=False;self.startbtn.configure(state='normal');self.stopbtn.configure(state='disabled');self.exportbtn.configure(state='normal' if self.results else 'disabled');self.msg.set('Scan stopped.');messagebox.showerror('Error',ev[1])
                elif k=='export_progress':
                    _,done,total,copied,failed,name,bytes_done=ev
                    if self.export_dialog is not None:
                        self.export_bar.configure(maximum=max(1,total),value=done)
                        pct=100*done/total if total else 100
                        self.export_label.set(f'{done}/{total} processed ({pct:.0f}%) | Copied: {copied} | Errors: {failed}')
                        self.export_file.set(('Cancelling after current file…' if self.export_cancel.is_set() else ('Copying: '+name if name else ('Preparing next file…' if done<total else 'Saving export report…')))+f'\n{bytes_done/1048576:,.1f} MiB copied')
                elif k=='export_done':self.finish_export(*ev[1:])
                elif k=='export_error':self.finish_export(None,[],None,ev[1])
                elif k=='roi' and ev[1]==self.preview_token and not self.busy:
                    _,_,r,m=ev;r.regions=[m];r.manual_region=True;r.mode='Manual region';reclassify(r,*self.scan_thresholds);self.persist(r);group_bursts(self.results);self.refresh();self.preview();self.msg.set('Selected subject measured. Export to save.')
                elif k=='roi_error' and ev[1]==self.preview_token:messagebox.showerror('Subject measurement',ev[2])
                elif k=='preview' and ev[1]==self.preview_token:
                    if ev[2] is None:self.pic.configure(image='',text=ev[3])
                    else:self.photo=ImageTk.PhotoImage(ev[2]);self.pic.configure(image=self.photo,text='');self.preview_size=ev[4];self.preview_display=ev[2].size;self.preview_ready=ev[1]
        except queue.Empty:pass
        self.w.after(100,self.poll)
    def add(self,r,i):
        f={'KEEP':'SHARP','REJECT':'BLUR'}.get(self.filt.get(),self.filt.get())
        if f=='ALL' or f==r.final or (f=='BEST' and r.best) or (f=='MISSED FOCUS' and any('missed focus' in v.lower() for v in r.flags)) or (f=='MOTION' and any('motion' in v.lower() for v in r.flags)) or (f=='CLOSED EYES' and any('both eyes closed' in v.lower() for v in r.flags)) or (f=='PERSONAL' and r.learned):self.tree.insert('','end',iid=str(i),values=(r.file,{'SHARP':'KEEP','BLUR':'REJECT'}.get(r.final,r.final), r.score if r.score is not None else '—',r.mode,r.faces,r.group+(' ★' if r.best else '')),tags=(r.final,))
    def update_count(self):
        c=Counter(r.final for r in self.results);self.count.set(f'Total {len(self.results)}  |  KEEP {c["SHARP"]}  REJECT {c["BLUR"]}  REVIEW {c["REVIEW"]}  ERROR {c["ERROR"]}')
    def refresh(self):
        sel=self.tree.selection();self.tree.delete(*self.tree.get_children())
        for i,r in enumerate(self.results):self.add(r,i)
        if sel and self.tree.exists(sel[0]):self.tree.selection_set(sel[0])
        self.update_count()
    def selected(self):
        s=self.tree.selection();return self.results[int(s[0])] if s else None
    def preview(self,event=None):
        r=self.selected()
        if r is None:return
        choices=['Full photo','Detail map']+([] if r.manual_region else [e.side for e in r.eyes])+[m['label'] for m in r.regions]+([] if r.manual_region else [m['label'] for m in r.scene.get('vlm',{}).get('measurements',[])]);self.viewbox.configure(values=choices)
        if self.view.get() not in choices:self.view.set('Full photo')
        self.detail.configure(text=f'{r.meta.get("camera","Unknown camera")} • {r.meta.get("profile","Unknown lens")} ({r.meta.get("profile_source","unverified")}) • {r.meta.get("focal","?")}mm f/{r.meta.get("aperture","?")} ISO {r.meta.get("iso","?")}\n{r.file} | Final: { {'SHARP':'KEEP','BLUR':'REJECT'}.get(r.final,r.final)} | AI: { {'SHARP':'KEEP','BLUR':'REJECT'}.get(r.status,r.status)} | {r.mode} | {r.best}\n'+r.reason+'\n'+ ' | '.join(f"Subject {a.get('person',a.get('subject','?'))}: {a['state']}" for a in r.scene.get('focus_decision',{}).get('subjects',[]))+'\n'+' • '.join(f'{e.side}: {e.score if e.score is not None else e.reason}' for e in r.eyes))
        self.preview_token+=1;token=self.preview_token;self.pic.configure(image='',text='Loading RAW preview…');root=self.root;mode=self.view.get();maxw=max(350,self.pic.winfo_width()-12);maxh=max(300,self.pic.winfo_height()-12)
        if self.preview_job is not None:self.preview_job.cancel()
        self.preview_job=self.preview_pool.submit(self.render,root,r,mode,maxw,maxh,token)
    def render(self,root,r,mode,maxw,maxh,token):
        try:
            p=root/r.file; key=(str(p),p.stat().st_mtime_ns)
            if self.preview_cache is None or self.preview_cache[0]!=key:self.preview_cache=(key,read_native(p))
            native=self.preview_cache[1];im=Image.fromarray(display_rgb(native));w,h=im.size
            if mode=='Full photo':
                im.thumbnail((maxw,maxh),Image.Resampling.LANCZOS);sx,sy=im.width/w,im.height/h;draw=ImageDraw.Draw(im)
                if not r.manual_region:
                    for box in r.scene.get('people_boxes',[])+r.scene.get('other_faces',[]):draw.rectangle(tuple(v*(sx if i%2==0 else sy) for i,v in enumerate(box)),outline='#9aa5b1',width=1)
                for box in ([] if r.manual_region else r.boxes):draw.rectangle(tuple(v*(sx if i%2==0 else sy) for i,v in enumerate(box)),outline='#e9b949',width=2)
                for m in r.regions:draw.rectangle(tuple(v*(sx if i%2==0 else sy) for i,v in enumerate(m['box'])),outline='#ff8d45',width=2)
                for m in ([] if r.manual_region else r.scene.get('vlm',{}).get('measurements',[])):draw.rectangle(tuple(v*(sx if i%2==0 else sy) for i,v in enumerate(m['box'])),outline='#6e9bff',width=3)
                for e in ([] if r.manual_region else r.eyes):draw.rectangle(tuple(v*(sx if i%2==0 else sy) for i,v in enumerate(e.box)),outline='#00e6b0',width=2)
            elif mode=='Detail map':
                im=Image.fromarray(focus_overlay(native));im.thumbnail((maxw,maxh),Image.Resampling.LANCZOS)
            else:
                box=next((e.box for e in r.eyes if e.side==mode),None);box=box if box is not None else next(m['box'] for m in r.regions+r.scene.get('vlm',{}).get('measurements',[]) if m['label']==mode);x,y,X,Y=box;cx=(x+X)//2;cy=(y+Y)//2;hw=min(maxw//2,max(80,X-x));hh=min(maxh//2,max(60,Y-y));im=im.crop(clip((cx-hw,cy-hh,cx+hw,cy+hh),w,h)) # native pixels, no scaling
            self.q.put(('preview',token,im,'',(w,h) if mode=='Full photo' else None))
        except Exception as e:self.q.put(('preview',token,None,str(e)))
    def roi_start(self,event):
        self.roi_origin=None
        if self.busy or self.view.get()!='Full photo' or getattr(self,'preview_ready',-1)!=self.preview_token or not getattr(self,'preview_size',None):return
        self.roi_origin=(event.x,event.y,self.preview_token)
    def roi_end(self,event):
        origin=getattr(self,'roi_origin',None);self.roi_origin=None;r=self.selected()
        if not origin or r is None or origin[2]!=self.preview_token or self.busy:return
        dw,dh=self.preview_display; w,h=self.preview_size
        ox=(self.pic.winfo_width()-dw)/2;oy=(self.pic.winfo_height()-dh)/2
        x,X=sorted((origin[0],event.x));y,Y=sorted((origin[1],event.y))
        if min(X-x,Y-y)<12:return
        box=clip(((x-ox)*w/dw,(y-oy)*h/dh,(X-ox)*w/dw,(Y-oy)*h/dh),w,h)
        if min(box[2]-box[0],box[3]-box[1])<48:return
        self.msg.set('Measuring chosen subject area…');root=self.root; token=self.preview_token
        def job():
            try:self.q.put(('roi',token,r,region_measure(read_native(root/r.file),box,'Manual subject')))
            except Exception as e:self.q.put(('roi_error',token,str(e)))
        self.preview_pool.submit(job)
    def override(self,s):
        if self.busy:return
        r=self.selected()
        if r is None or r.status=='ERROR':return
        r.manual='' if s=='AUTO' else s;self.learn_record(r);self.persist(r);group_bursts(self.results);self.refresh();self.preview();self.msg.set('Manual status changed. Export to save updated CSV.')
    def persist(self,r):
        if self.cache is None:return
        try:
            key=file_key(self.root/r.file,self.scan_gpu)
            if cached_result(self.cache,r.file,key) is None:raise RuntimeError('Source changed or cache missing; rescan first')
            remember_result(self.cache,r,key);save_cache(self.root,self.cache)
        except Exception as e:messagebox.showwarning('Cache',f'Could not save decision: {e}. Export CSV to preserve it.')
    def nav_key(self,event,direction):
        if isinstance(event.widget,(tk.Entry,ttk.Entry,ttk.Combobox)):return
        ids=self.tree.get_children();sel=self.tree.selection()
        if ids:
            i=ids.index(sel[0])+direction if sel and sel[0] in ids else 0
            target=ids[max(0,min(len(ids)-1,i))];self.tree.selection_set(target);self.tree.see(target)
        return 'break'
    def hotkey(self,event,decision):
        if isinstance(event.widget,(tk.Entry,ttk.Entry,ttk.Combobox)) or self.busy:return
        sel=self.tree.selection();ids=self.tree.get_children()
        if not sel:return
        i=ids.index(sel[0]);self.override(decision);new=self.tree.get_children()
        if new:
            j=i+1 if sel[0] in new else i
            target=new[min(j,len(new)-1)];self.tree.selection_set(target);self.tree.see(target)
        return 'break'
    def export_keep(self):
        if self.busy or not self.results:return
        if self.scan_performance and not self.scan_performance.get('complete',True):
            if not messagebox.askyesno('Partial scan','Only part of this folder was scanned. Export selected photos from the partial scan anyway?'):return
        n=sum(r.final=='SHARP' for r in self.results)
        if not n:messagebox.showinfo('KEEP','No SHARP / manually kept photos.');return
        dest=filedialog.askdirectory(title='Choose PC destination for Android transfer')
        if not dest:return
        target=Path(dest).resolve();source=self.root.resolve()
        if target==source or (source in target.parents and (source/OUT) not in (target,*target.parents)):
            messagebox.showerror('Destination','Choose a folder outside the source tree to avoid scanning exported duplicates.');return
        try:size=sum((self.root/r.file).stat().st_size for r in self.results if r.final=='SHARP')
        except OSError as e:messagebox.showerror('Export',str(e));return
        if not messagebox.askyesno('KEEP',f'Copy {n} selected photos ({size/1073741824:.2f} GiB) to a new dated folder? Originals remain untouched.'):return
        if shutil.disk_usage(target).free<size:messagebox.showerror('Export','Not enough free storage for the selected originals.');return
        self.dest=target;self.begin_export('keep')
    def export(self):
        if self.busy or not self.results:return
        choice=messagebox.askyesnocancel('Export','Copy NEF files into status folders as well?\nYes = CSV + copies (extra storage)\nNo = CSV only\nCancel = return')
        if choice is None:return
        self.begin_export(choice)
    def begin_export(self,mode):
        if self.busy or not self.results:return
        snapshot=copylib.deepcopy(self.results);root=self.root;thresholds=self.scan_thresholds;destination=self.dest if mode=='keep' else None;xmp=self.xmp.get();scan_performance=copylib.deepcopy(self.scan_performance);self.dest=None
        self.busy=True;self.export_cancel.clear()
        for btn in (self.startbtn,self.exportbtn,self.keepbtn,self.openbtn,self.applybtn):btn.configure(state='disabled')
        d=tk.Toplevel(self.w);self.export_dialog=d;d.title('Export photos' if mode else 'Export CSV');d.transient(self.w);d.resizable(False,False);d.protocol('WM_DELETE_WINDOW',self.cancel_export if mode else lambda:None)
        body=ttk.Frame(d,padding=18);body.pack(fill='both',expand=True)
        total=sum(r.final!='ERROR' and (mode!='keep' or r.final=='SHARP') for r in snapshot) if mode else 0
        self.export_label=tk.StringVar(value=f'0/{total} processed (0%)' if mode else 'Writing CSV and settings…')
        self.export_file=tk.StringVar(value='Preparing report…')
        ttk.Label(body,text='Export KEEP only' if mode=='keep' else ('Export all categories' if mode else 'Export CSV only'),font=('Segoe UI',14,'bold')).pack(anchor='w',pady=(0,10))
        ttk.Label(body,textvariable=self.export_label).pack(anchor='w');self.export_bar=ttk.Progressbar(body,length=440,maximum=max(1,total),mode='determinate' if mode else 'indeterminate');self.export_bar.pack(fill='x',pady=9)
        if not mode:self.export_bar.start(12)
        ttk.Label(body,textvariable=self.export_file,wraplength=440,justify='left',width=60).pack(anchor='w',pady=4)
        self.cancel_export_btn=ttk.Button(body,text='Cancel after current file',command=self.cancel_export,state='normal' if mode else 'disabled');self.cancel_export_btn.pack(anchor='e',pady=(10,0))
        d.grab_set();self.msg.set('Export in progress. Original photos remain untouched.')
        def job():
            try:
                out,fail=write_results(root,snapshot,*thresholds,copy=mode,progress=lambda *args:self.q.put(('export_progress',*args)),cancel=self.export_cancel,destination=destination,xmp=xmp,scan_performance=scan_performance)
                report=json.loads((out/'export_report.json').read_text(encoding='utf-8')) if mode else None
                self.q.put(('export_done',out,fail,report,None))
            except Exception as e:self.q.put(('export_error',str(e)))
        threading.Thread(target=job,daemon=True).start()
    def cancel_export(self):
        if self.export_dialog is None:return
        self.export_cancel.set();self.cancel_export_btn.configure(state='disabled');self.export_file.set('Cancelling after current file…')
    def finish_export(self,out,fail,report,error):
        if self.export_dialog is not None:
            self.export_bar.stop();self.export_dialog.grab_release();self.export_dialog.destroy();self.export_dialog=None
        self.busy=False
        for btn in (self.startbtn,self.exportbtn,self.keepbtn,self.applybtn):btn.configure(state='normal')
        if out is not None:self.output=out
        self.openbtn.configure(state='normal' if self.output else 'disabled')
        if error:self.msg.set('Export failed. Check output folder for partial results.');messagebox.showerror('Export failed',error);return
        if report:
            title='Export cancelled' if report['cancelled'] else ('Export completed with errors' if fail else 'Export completed')
            summary=f"{report['copied']}/{report['planned']} photos copied. {report['failed']} errors; {report['not_processed']} not processed.\n{report['copied_bytes']/1048576:,.1f} MiB copied.\n\n{out}"
        else:title='CSV saved';summary=str(out)
        self.msg.set(title+': '+str(out));self.refresh()
        if report and report.get('sidecar_errors'):summary+='\nXMP errors: '+str(len(report['sidecar_errors']))+' (see export_report.json)'
        if fail or (report and report.get('sidecar_errors')):messagebox.showwarning(title,summary+'\nSee export report.')
        else:messagebox.showinfo(title,summary)
    def open_results(self):
        if self.output:
            if os.name=='nt':os.startfile(self.output)
            else:
                import subprocess
                subprocess.Popen(['open' if sys.platform=='darwin' else 'xdg-open',str(self.output)])

if __name__=='__main__':
    import traceback
    def crash_report(*args):
        try:
            APP_DATA.mkdir(parents=True,exist_ok=True)
            with (APP_DATA/'errors.log').open('a',encoding='utf-8') as log:traceback.print_exception(*args,file=log)
        except OSError:pass
        try:messagebox.showerror('Portrait Focus','Unexpected error. See %LOCALAPPDATA%/PortraitFocus/errors.log for details.\n'+str(args[1]))
        except Exception:traceback.print_exception(*args)
    sys.excepthook=crash_report
    w=tk.Tk();w.report_callback_exception=crash_report;App(w);w.mainloop()
