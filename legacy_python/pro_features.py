"""V7 optional evidence, local preferences and safe metadata exports."""
from pathlib import Path
import json, math, os, statistics, time, xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from PIL import Image, ImageOps


def metadata(path):
    out={}
    try:
        with Image.open(path) as im:
            e=im.getexif(); sub=e.get_ifd(34665)
            def val(k): return sub.get(k,e.get(k))
            for name,k in [('camera',272),('make',271),('lens_model',42036)]:
                if val(k):out[name]=str(val(k)).strip('\x00 ')
            for name,k in [('focal',37386),('aperture',33437),('shutter',33434),('iso',34855),('max_aperture_apex',37381)]:
                try:
                    v=float(val(k))
                    if math.isfinite(v) and v>0:out[name]=v
                except (ValueError,TypeError,ZeroDivisionError):pass
            spec=val(42034)
            if spec:
                try:out['lens_spec']=[float(x) for x in spec]
                except (TypeError,ValueError,ZeroDivisionError):pass
    except Exception:pass
    out.update(lens_profile(out));return out


def lens_profile(m):
    name=m.get('lens_model','').lower(); f=m.get('focal',0); a=m.get('aperture',99); spec=m.get('lens_spec',[])
    if '35mm' in name and ('yongnuo' in name or 'yn' in name):p,why='YN 35mm f/2','EXIF lens model'
    elif '18-55' in name or '18–55' in name:p,why='18-55mm VR','EXIF focal range (VR variant not verified)'
    elif '70-300' in name or '70–300' in name:p,why='70-300mm VR','EXIF focal range (VR variant not verified)'
    elif name:p,why='Other lens','EXIF lens model'
    elif len(spec)>=2 and spec[:2]==[18.,55.]:p,why='18-55mm VR','EXIF lens specification; inferred'
    elif len(spec)>=2 and spec[:2]==[70.,300.]:p,why='70-300mm VR','EXIF lens specification; inferred'
    elif abs(f-35)<.1 and (a<3.5 or abs(m.get('max_aperture_apex',99)-2)<.15):p,why='YN 35mm f/2','Inferred from supplied lens inventory and EXIF'
    elif 70<=f<=300:p,why='70-300mm VR','Inferred from supplied lens inventory and focal length'
    elif 18<=f<=55 and abs(f-35)>.1:p,why='18-55mm VR','Inferred from supplied lens inventory and focal length'
    else:p,why='Unknown','Insufficient metadata; no lens adjustment'
    return {'profile':p,'profile_source':why}


def profile_cutoffs(m,low,high):
    # Modest relaxation only for KEEP cutoff; never lower reject evidence requirement.
    p=m.get('profile');f=m.get('focal',0);a=m.get('aperture',99)
    factor=.90 if p=='YN 35mm f/2' and a<=2.2 else .93 if p=='70-300mm VR' and f>=200 else 1.
    return low,max(low+.01,high*factor)


def tiles_for(pixels,boxes,max_tiles=24):
    h,w=pixels.shape[:2]; result=[]
    for box in boxes[:8]:
        x,y,X,Y=map(int,box);x=max(0,x);y=max(0,y);X=min(w,X);Y=min(h,Y)
        if min(X-x,Y-y)<64:continue
        for cy in np.linspace(y+32,Y-32,3).astype(int):
            for cx in np.linspace(x+32,X-32,3).astype(int):
                crop=pixels[cy-32:cy+32,cx-32:cx+32]
                if crop.shape[:2]!=(64,64):continue
                g=cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY).astype(np.float32)
                if pixels.dtype==np.uint16:g/=257.
                if g.std()>=9 and np.mean((g<4)|(g>251))<.45:result.append(g)
                if len(result)>=max_tiles:return result
    return result


def pixel_features(tiles,use_gpu=False):
    """Native 64x64 samples, same finite-difference equation CPU/CUDA."""
    if not tiles:return {'backend':'none','tiles':0}
    a=np.stack(tiles).astype(np.float32);backend='CPU'
    def calc(x,mean,absfn):
        dx=x[:,1:-1,2:]-x[:,1:-1,:-2];dy=x[:,2:,1:-1]-x[:,:-2,1:-1]
        lap=x[:,1:-1,2:]+x[:,1:-1,:-2]+x[:,2:,1:-1]+x[:,:-2,1:-1]-4*x[:,1:-1,1:-1]
        ex=mean(dx*dx);ey=mean(dy*dy);detail=mean(lap*lap)
        return ex,ey,detail
    if use_gpu:
        try:
            import torch
            if torch.cuda.is_available():
                with torch.inference_mode():
                    x=torch.from_numpy(a).to('cuda');v=calc(x,lambda t:t.mean(dim=(1,2)),torch.abs);ex,ey,de=[t.cpu().numpy() for t in v];backend='CUDA'
            else:raise RuntimeError('CUDA unavailable')
        except Exception:
            ex,ey,de=calc(a,lambda t:t.mean(axis=(1,2)),np.abs);backend='CPU fallback'
    else:ex,ey,de=calc(a,lambda t:t.mean(axis=(1,2)),np.abs)
    anis=np.maximum(ex,ey)/np.maximum(1,np.minimum(ex,ey));direction=np.sign(ex-ey)
    # Directional edges are not necessarily motion: repeated coherent direction is only a flag.
    return {'backend':backend,'tiles':len(a),'detail':round(float(np.median(de)),3),'anisotropy':round(float(np.median(anis)),3),'coherence':round(float(abs(direction.mean())),3)}


def evidence_flags(r):
    m=r.meta; p=r.pixels
    good=lambda seq:[v['score'] for v in seq if v.get('score') is not None and v.get('tiles',0)>=2]
    sub=good(r.native);bg=good(r.background);flags=[]
    eyes=[e.score for e in r.eyes if e.score is not None]
    if sub and bg and statistics.median(bg)>statistics.median(sub)+.10 and (not eyes or max(eyes)<3):flags.append('Possible missed focus: outside detail stronger')
    f=m.get('focal',0);s=m.get('shutter',0)
    risk=bool(f and s and s>1/(1.5*f))
    if p.get('tiles',0)>=5 and p.get('anisotropy',0)>=3 and p.get('coherence',0)>=.8 and risk:flags.append('Possible motion blur: directional edges + slow shutter')
    elif risk:flags.append('Slow shutter: inspect motion (VR / subject motion unknown)')
    # Only bilateral high blink probability, both eye boxes large enough. Never assume from missing face.
    by={}
    for e in r.eyes:by.setdefault(e.side.rsplit(' ',1)[0],[]).append(e)
    closed=[k for k,v in by.items() if len(v)==2 and all(e.blink is not None and e.blink>=.85 and e.width>=48 for e in v)]
    if closed:flags.append('Likely both eyes closed: '+', '.join(closed))
    return flags


def features(r):
    med=lambda s:statistics.median(s) if s else None
    eye=med([e.score for e in r.eyes if e.score is not None]);sub=med([v['score'] for v in r.native if v.get('score') is not None]);bg=med([v['score'] for v in r.background if v.get('score') is not None]);
    if sub is None or bg is None:return None
    if r.mode!='Subject' and eye is None:return None
    return [math.log1p(eye or 0)/3,sub*3,(bg-sub)*4]


class Learning:
    def __init__(self,path):
        self.path=Path(path);self.rows={}
        try:self.rows=json.loads(self.path.read_text())['rows']
        except (OSError,ValueError,KeyError,TypeError):pass
    def save(self):
        self.path.parent.mkdir(parents=True,exist_ok=True);tmp=self.path.with_suffix('.tmp');tmp.write_text(json.dumps({'version':1,'rows':self.rows},allow_nan=False));os.replace(tmp,self.path)
    def record(self,key,r):
        v=features(r)
        if r.manual in ('SHARP','BLUR') and v is not None:self.rows[key]={'x':v,'mode':r.mode,'lens':r.meta.get('profile','Unknown'),'label':r.manual}
        else:self.rows.pop(key,None)
        self.save()
    def suggest(self,key,r):
        v=features(r)
        if v is None:return None
        rows=[a for k,a in self.rows.items() if k!=key and a['mode']==r.mode and a['lens']==r.meta.get('profile','Unknown')]
        if any(sum(a['label']==s for a in rows)<5 for s in ('SHARP','BLUR')):return None
        near=sorted((math.dist(v,a['x']),a['label']) for a in rows)[:5]
        if near[-1][0]>.35 or len({a[1] for a in near})!=1:return None
        return near[0][1]


def photo_key(root,r):
    p=Path(root)/r.file;st=p.stat();return f'{p.resolve()}|{st.st_size}|{st.st_mtime_ns}'


def write_xmp(path,status):
    # Only create NEW sidecar files in export tree. Never touch original sidecars.
    ns='http://ns.adobe.com/xap/1.0/';rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#';meta='adobe:ns:meta/'
    for prefix,url in [('x',meta),('rdf',rdf),('xmp',ns)]:ET.register_namespace(prefix,url)
    x=ET.Element('{'+meta+'}xmpmeta');d=ET.SubElement(ET.SubElement(x,'{'+rdf+'}RDF'),'{'+rdf+'}Description',{'{'+rdf+'}about':'','{'+ns+'}Rating':str({'SHARP':5,'REVIEW':0,'BLUR':-1}[status])})
    with Path(path).open('xb') as f:f.write(ET.tostring(x,encoding='utf-8',xml_declaration=True))


def thumbnail(path,size=(180,130)):
    if path.suffix.lower() in {'.nef','.nrw','.dng','.cr2','.cr3','.arw','.raf','.rw2'}:
        try:
            import rawpy,io
            with path.open('rb') as f,rawpy.imread(f) as raw:
                t=raw.extract_thumb();im=Image.open(io.BytesIO(t.data)).copy() if t.format==rawpy.ThumbFormat.JPEG else Image.fromarray(t.data)
            # Embedded preview may already be oriented. Match aspect to main EXIF orientation if possible.
            with Image.open(path) as src:o=src.getexif().get(274,1)
            if o in (5,6,7,8) and im.width>im.height:im=im.transpose({5:Image.Transpose.TRANSPOSE,6:Image.Transpose.ROTATE_270,7:Image.Transpose.TRANSVERSE,8:Image.Transpose.ROTATE_90}[o])
        except Exception:
            # No full RAW decode on gallery thread; use TIFF thumbnail if available.
            with Image.open(path) as src:im=ImageOps.exif_transpose(src).convert('RGB')
    else:
        with Image.open(path) as src:im=ImageOps.exif_transpose(src).convert('RGB')
    im.thumbnail(size,Image.Resampling.LANCZOS);return im.convert('RGB')


def benchmark(paths,decode,workers=(1,2,4,6,8),stop=None,notify=None):
    report=[]
    def consume(p):
        x=decode(p);return x.shape
    for w in workers:
        if stop and stop.is_set():break
        t=time.perf_counter();n=0;errors=0
        with ThreadPoolExecutor(max_workers=w) as pool:
            for i in range(0,len(paths),w):
                if stop and stop.is_set():break
                fs=[pool.submit(consume,p) for p in paths[i:i+w]]
                for f in fs:
                    try:f.result();n+=1
                    except Exception:errors+=1
        elapsed=time.perf_counter()-t;row={'workers':w,'photos':n,'errors':errors,'seconds':round(elapsed,3),'photos_per_second':round(n/max(.0001,elapsed),3)};report.append(row)
        if notify:notify(row)
    return report


def pixel_benchmark(tiles,iterations=20):
    """Compare end-to-end small sample feature extraction, including GPU transfers."""
    if not tiles:return {'available':False,'reason':'No textured native sample'}
    a=pixel_features(tiles,False);b=pixel_features(tiles,True)
    if b['backend']!='CUDA':return {'available':False,'reason':b['backend']}
    def measure(gpu):
        t=time.perf_counter()
        for _ in range(iterations):pixel_features(tiles,gpu)
        return round((time.perf_counter()-t)*1000/iterations,3)
    cpu,gpu=measure(False),measure(True)
    return {'available':True,'tiles':len(tiles),'iterations':iterations,'cpu_ms':cpu,'cuda_ms':gpu,'recommended':'CUDA' if gpu<cpu else 'CPU','detail_delta':abs(a['detail']-b['detail'])}
