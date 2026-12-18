from pathlib import Path
import urllib.request, sys, shutil
base=Path(__file__).resolve().parent/'models';base.mkdir(exist_ok=True)
models={'face_landmarker.task':'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'}
if '--gpu' in sys.argv:models['yolov8n.pt']='https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt'
for name,url in models.items():
    path=base/name
    if path.exists() and path.stat().st_size>100000:continue
    print('Downloading',name,flush=True)
    tmp=path.with_suffix(path.suffix+'.part')
    with urllib.request.urlopen(url,timeout=90) as response,tmp.open('wb') as f:shutil.copyfileobj(response,f)
    if tmp.stat().st_size<100000:raise RuntimeError('Incomplete model download')
    tmp.replace(path)
print('Models ready.')
