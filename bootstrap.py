"""One-click local setup; only installs missing dependencies inside .venv."""
import os, sys, subprocess, shutil, time
from pathlib import Path

BASE=Path(__file__).resolve().parent
PY=sys.executable
os.chdir(BASE)

def run(args,check=True,env=None):
    print('>',subprocess.list2cmdline([str(a) for a in args]),flush=True)
    return subprocess.run([str(a) for a in args],check=check,env=env).returncode

def probe(code):
    return subprocess.run([PY,'-c',code]).returncode==0

def ollama_path():
    hit=shutil.which('ollama')
    if hit:return hit
    p=Path(os.environ.get('LOCALAPPDATA',''))/'Programs'/'Ollama'/'ollama.exe'
    return str(p) if p.is_file() else None

def main():
    print('[1/4] Checking Python environment',flush=True)
    if not probe('import tkinter, cv2, numpy, PIL, rawpy, mediapipe; from mediapipe.tasks import vision'):
        run([PY,'-m','pip','install','-r','requirements.txt'])
    gpu=probe('import torch, ultralytics; assert torch.cuda.is_available()')
    if not gpu and shutil.which('nvidia-smi'):
        print('CUDA libraries missing or unusable; attempting setup.',flush=True)
        try:
            if not probe('import torch, torchvision; assert torch.cuda.is_available()'):
                run([PY,'-m','pip','install','torch==2.8.0','torchvision==0.23.0','--index-url','https://download.pytorch.org/whl/cu128'])
            run([PY,'-m','pip','install','ultralytics==8.3.200','opencv-python==4.11.0.86','numpy==1.26.4'])
            gpu=probe('import torch, ultralytics; assert torch.cuda.is_available()')
        except subprocess.CalledProcessError: print('GPU setup unavailable; CPU face mode will continue.')
    print('[2/4] Checking detection models',flush=True)
    run([PY,'setup_models.py']+(['--gpu'] if gpu else []))
    print('[3/4] Checking local Ollama and vision model',flush=True)
    import local_vision as v
    mode='Smart Hybrid'; server=None; log=None
    env=dict(os.environ,OLLAMA_HOST='127.0.0.1:11434',OLLAMA_NO_CLOUD='1',OLLAMA_NUM_PARALLEL='1',OLLAMA_MAX_LOADED_MODELS='1')
    try:
        cli=ollama_path()
        if not cli:
            if not shutil.which('winget'):raise RuntimeError('Winget not found. Install Ollama from https://ollama.com/download/windows then run again.')
            run(['winget','install','--id','Ollama.Ollama','-e','--accept-package-agreements','--accept-source-agreements'])
            cli=ollama_path()
            if not cli:raise RuntimeError('Ollama executable not found after installation. Reopen Run.bat.')
        try:v.api('/api/version')
        except Exception:
            log=(BASE/'ollama_local.log').open('a',encoding='utf-8')
            server=subprocess.Popen([cli,'serve'],env=env,stdout=log,stderr=subprocess.STDOUT)
            for _ in range(30):
                try:v.api('/api/version',timeout=2);break
                except Exception:time.sleep(1)
            else:raise RuntimeError('Local Ollama server did not start. See ollama_local.log.')
        installed={m.get('name') for m in v.api('/api/tags').get('models',[])}
        if v.MODEL not in installed:
            print('First-time model download: approximately 3.3 GB. Internet required.',flush=True)
            run([cli,'pull',v.MODEL],env=env)
        if v.MODEL not in {m.get('name') for m in v.api('/api/tags').get('models',[])}:raise RuntimeError('Model not available on local server')
        print('Local model ready:',v.MODEL,flush=True)
    except Exception as e:
        print('Local AI setup failed:',e,flush=True)
        if input('Open Fast mode without VLM? [y/N]: ').strip().lower()!='y':
            if server is not None:server.terminate()
            if log:log.close()
            return 1
        mode='Fast'
    print('[4/4] Launching Portrait Focus',flush=True)
    try:return run([PY,'portrait_focus.py'],check=False,env=dict(os.environ,PF_AI_MODE=mode,PF_GPU_AVAILABLE='1' if gpu else '0'))
    finally:
        if server is not None and server.poll() is None:
            server.terminate()
            try:server.wait(timeout=5)
            except subprocess.TimeoutExpired:server.kill();server.wait()
        if log:log.close()

if __name__=='__main__':
    try:sys.exit(main())
    except Exception as e:print('Setup failed:',e,flush=True);sys.exit(1)
