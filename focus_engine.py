"""V9: subject-first evidence fusion. No filename or session-specific rules.
Edge spread is a new experimental measurement, not a calibrated optical PSF.
The old scores remain useful as independent corroboration, never as probabilities.
"""
import math, statistics
from quality_policy import iou, eye_sets, valid, whole_soft


def number(x):
    return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)


def edge(m):
    e=m.get('edge',{})
    if e.get('count',0)>=12 and number(e.get('p25')) and number(e.get('median')):
        return e
    return None


def state(m,eyes,low,high,group=False,semantic=None):
    """A single subject, with three possible states and explicit missing evidence."""
    if not valid(m,2):return 'UNKNOWN','insufficient native texture'
    n=m['score']; es=[e.score for e in eyes if number(e.score) and e.score>=0]
    best=max(es,default=None); e=edge(m); q=edge(semantic or {})
    # Geometry-normalized eye score is positive evidence, not a blur veto by
    # itself if tiny or absent. Require native corroboration for either extreme.
    sem=semantic['score'] if semantic is not None and valid(semantic,2) else None
    widths=[x.width for x in eyes if number(x.score) and number(x.width)]
    cutoff=high if not group else max(low,high*(.50 if widths and max(widths)<=90 else .65))
    if best is not None and best>=cutoff and n>=1.12 and (sem is None or sem>=1.10):
        if e and e['p25']>5.5:return 'UNKNOWN','eye/native edge spread disagreement'
        return 'SHARP','strong eye and native detail'
    # Native edge evidence can resolve small-eye or borderline eye scores,
    # but cannot override an actually low eye score.
    if (best is None or best>=low) and n>=1.16 and e and e['count']>=24 and e['p25']<=3.2 and e['median']<=4.5 and (sem is None or sem>=1.12):
        return 'SHARP','sharp native edge profiles corroborate face focus'
    # Missing eyes may be resolved by genuinely sharp native edges, not simply
    # smooth skin, and never override measured very soft eyes.
    if best is None and n>=1.28 and (sem is None or sem>=1.22):
        if e and e['p25']<=3.8:return 'SHARP','small/missing eye: strong native edges'
        if not e and n>=1.40:return 'SHARP','strong native detail (legacy samples)'
    # Broad edge profiles corroborate low contrast-normalized gradient ratio.
    # A genuinely crisp edge or any strong eye conflicts with a blur claim.
    crisp=bool(e and e['p25']<=2.5 and e['median']<=4.0)
    if (best is None or best<low) and n<=1.10 and m.get('tiles',0)>=3 and not crisp:
        if sem is not None and sem>1.25:return 'UNKNOWN','semantic crop contains stronger detail'
        if best is not None or (e and e['p25']>=4.5) or (sem is not None and sem<=1.10):
            return 'BLUR','low native detail corroborated by soft eye/edge/second crop'
    if best is None and n<=1.14 and e and e['p25']>=5.0 and (sem is None or sem<=1.25) and not (q and q['p25']<=2.5):
        return 'BLUR','broad native edges with low detail'
    return 'UNKNOWN','borderline or conflicting focus evidence'


def candidates(box,people):
    if not box or len(box)!=4:return []
    x,y,X,Y=box; area=(X-x)*(Y-y)
    if area<=0:return []
    cx,cy=(x+X)/2,(y+Y)/2
    hits=[]
    for i,(a,b,A,B) in enumerate(people):
        inter=max(0,min(X,A)-max(x,a))*max(0,min(Y,B)-max(y,b))
        if a<=cx<=A and b<=cy<=b+.55*(B-b) and inter/area>=.65: hits.append(i)
    return hits


def assignment(boxes,people):
    """Unique one-to-one global assignment, including overlapping body boxes."""
    if not boxes or len(boxes)>len(people) or len(people)>8:return None
    choices=[candidates(b,people) for b in boxes];out=[]
    def walk(i,used,seq):
        if len(out)>1:return
        if i==len(choices):out.append(seq);return
        for j in choices[i]:
            if j not in used:walk(i+1,used|{j},seq+[j])
    walk(0,set(),[])
    return out[0] if len(out)==1 else None



def face_evidence(r):
    """Map independently detected faces and VLM proposals to unique people.
    Missing/extra detections are handled per person rather than equality of counts.
    """
    s=r.scene; people=s.get('people_boxes',[]);v=s.get('vlm') or {}
    certain=v.get('state')=='ok' and v.get('certain') is True
    if s.get('kind') not in ('people','ambiguous') or s.get('other_faces') or not people:return None
    if not r.faces or len(r.native)!=r.faces or len(r.boxes)!=r.faces:return None
    if certain and v.get('kind') not in ('portrait','group'):return None
    slots=[{'native':None,'semantic':None,'eyes':[]} for _ in people]; es=eye_sets(r)
    mapping=assignment(r.boxes,people)
    if mapping is None:return None
    for i,b in enumerate(r.boxes):
        j=mapping[i]
        slots[j].update(native=r.native[i],eyes=es[i],box=b)
    if certain:
        regs=v.get('regions',[]);ms=v.get('measurements',[])
        if len(regs)!=len(ms):return None
        mapping=assignment([reg.get('box') for reg in regs],people)
        if mapping is None:return None
        for j,reg,m in zip(mapping,regs,ms):
            b=reg.get('box')
            if iou(b,m.get('box'))<.85:return None
            if 'box' in slots[j] and iou(b,slots[j]['box'])<.20:return None
            # An unmatched proposal must explicitly be a face, not a prop.
            if slots[j]['native'] is None and 'face' not in reg.get('label','').lower():return None
            slots[j]['semantic']=m
        if any(x['semantic'] is None for x in slots):return None
    elif s.get('kind')!='people' or s.get('missing_people'):return None
    if any(x['native'] is None and x['semantic'] is None for x in slots):return None
    # A recovered face is based on a single measured region. It needs stronger
    # independent corroboration from the other measured faces and scene.
    return slots


def classify(r,low,high):
    s=r.scene;v=s.get('vlm') or {}; certain=v.get('state')=='ok' and v.get('certain') is True
    def finish(status,reason,subjects=()):
        return status,reason,list(subjects)
    slots=face_evidence(r)
    if slots:
        states=[]; recovered=[]
        for i,a in enumerate(slots):
            n=a['native'];m=a['semantic']
            if n is None:
                recovered.append(i)
                if valid(m,4) and m['score']<=1.10 and not (edge(m) and edge(m)['p25']<=2.5):st,why='BLUR','recovered face has low native detail'
                elif valid(m,4) and m['score']>=1.40 and edge(m) and edge(m)['p25']<=3.8:st,why='SHARP','recovered face has strong native edges'
                else:st,why='UNKNOWN','recovered face needs more detail'
            else:st,why=state(n,a['eyes'],low,high,len(slots)>1,m)
            states.append({'person':i+1,'state':st,'reason':why})
        labels=[a['state'] for a in states]
        if all(x=='BLUR' for x in labels):
            observed=[e.score for a in slots for e in a['eyes'] if number(e.score)]
            if not observed and not all(edge(a['native'] or a['semantic'] or {}) and edge(a['native'] or a['semantic'])['p25']>=4.5 for a in slots):
                return finish('REVIEW','no measured eyes and no sufficient broad-edge evidence',states)
            if recovered and (not observed or max(observed)>=low):return finish('REVIEW','recovered faces lack independent low eye evidence',states)
            # On ambiguous scenes no reject if a potentially sharp foreground
            # exists. A complete face-only people scene does not need bokeh.
            if recovered:
                outside=[m['score'] for m in r.background if valid(m,4)]
                if (not outside or max(outside)>1.25) and not all(edge(a['semantic'] or {}) and edge(a['semantic'])['p25']>=4.5 for a in slots):
                    return finish('REVIEW','recovered faces; outside detail or intent unresolved',states)
            why='all principal subjects corroborated soft'
            if any('missed focus' in x.lower() for x in r.flags):why+='; likely missed focus'
            return finish('BLUR',why,states)
        if all(x=='SHARP' for x in labels):
            blink=any(x.startswith('Likely both eyes closed') for x in r.flags)
            if blink and len(slots)==1 and r.blink_reject and s.get('face_fraction',0)>=.035:return finish('BLUR','optional closed-eye reject (not blur)',states)
            if blink and r.blink_review:return finish('REVIEW','possible closed eyes',states)
            if any(x.startswith('Possible motion blur') for x in r.flags):return finish('REVIEW','motion evidence conflicts with focus',states)
            return finish('SHARP','positive focus evidence on every principal subject',states)
        return finish('REVIEW','mixed or borderline principal subject evidence',states)
    # Detail shots: do not judge background eyes. A tight, certain semantic
    # proposal must correspond to a separately detected object or foreground body.
    if certain and v.get('kind')=='detail':
        regs=v.get('regions',[]);ms=v.get('measurements',[])
        if len(regs)==len(ms) and regs:
            states=[]
            for reg,m in zip(regs,ms):
                peers=[p for p in r.regions if valid(p,3) and not p.get('label','').startswith(('Center','Face ')) and iou(p.get('box'),reg.get('box'))>=.30]
                e=edge(m)
                if valid(m,3) and m['score']>=1.40 and (any(p['score']>=1.35 for p in peers) or (e and e['p25']<=3.0)):
                    st='SHARP'
                elif valid(m,4) and m['score']<=1.10 and peers and all(p['score']<=1.14 for p in peers) and not (e and e['p25']<=2.5):st='BLUR'
                else:st='UNKNOWN'
                states.append({'subject':reg.get('label','detail'),'state':st})
            if all(a['state']=='SHARP' for a in states):return finish('SHARP','intended detail has strong native edges',states)
            if all(a['state']=='BLUR' for a in states):return finish('BLUR','intended detail corroborated soft',states)
    if not v and s.get('kind')=='object' and len(r.regions)==1:
        m=r.regions[0];e=edge(m)
        if valid(m,4) and m['score']>=1.55 and (not e or e['p25']<=4.0):return finish('SHARP','detected object with positive detail')
    # A whole-frame fallback is independent of intended subject. Low-texture
    # tiles are omitted; a single sharp or unresolved textured area vetoes reject.
    g=s.get('global_focus',[])
    informative=[m for m in g if valid(m,3)]
    broad=(len(g)==16 and len(informative)>=10 and all(m['score']<=1.12 and edge(m) and edge(m)['p25']>=4.5 for m in informative))
    if (whole_soft(s) or broad) and not any(edge(m) and edge(m)['p25']<=2.5 for m in g) and not any(number(e.score) and e.score>=low for e in r.eyes) and not any(valid(m) and (m['score']>1.14 or (edge(m) and edge(m)['p25']<=2.5)) for m in r.native+r.regions+v.get('measurements',[])):
        return finish('BLUR','whole frame corroborated soft; no sharp subject evidence')
    return finish('REVIEW','intended subject unresolved or insufficient texture')


def decide(r,low,high):
    if r.manual_region or r.status=='ERROR':return
    status,reason,subjects=classify(r,low,high)
    r.status=status;r.reason='v9: '+reason
    r.scene['focus_decision']={'status':status,'reason':reason,'subjects':subjects}
    if r.flags:r.reason+='; '+'; '.join(r.flags)
    if r.learned:
        r.reason+='; Personal suggestion: '+r.learned
        # Do not turn weak or mixed evidence into KEEP merely on a learned label.
        # Explicit opt-in can only promote all-positive subject decisions; these
        # are already KEEP, so no additional automatic changes are made in v9.


def needs_vision(r,mode,low,high):
    if mode=='Fast':return False
    if mode=='Deep AI':return True
    status,_,_=classify(r,low,high)
    # Decisive detector-backed group/portrait results skip VLM; ambiguous
    # composition (foreground props, missing people) still gets VLM.
    if status=='REVIEW':return True
    if status=='BLUR':
        # Semantic confirmation still matters before discarding a creative shot.
        return not (r.faces>=2 and len(r.scene.get('people_boxes',[]))==r.faces and r.scene.get('kind')=='people' and all(valid(m,4) and m['score']<=1.08 for m in r.native))
    return False


def summary(results):
    from collections import Counter
    manual=[r for r in results if r.manual in ('SHARP','BLUR')]
    return {'engine':9,'photos':len(results),'automatic':dict(Counter(r.status for r in results)),
            'final':dict(Counter(r.final for r in results)),
            'review_reasons':dict(Counter(r.scene.get('focus_decision',{}).get('reason','legacy/manual region') for r in results if r.status=='REVIEW')),
            'manual_binary_labels':len(manual),'manual_exact_matches':sum(r.status==r.manual for r in manual),
            'false_reject_on_manual_keep':sum(r.status=='BLUR' and r.manual=='SHARP' for r in manual),
            'false_keep_on_manual_reject':sum(r.status=='SHARP' and r.manual=='BLUR' for r in manual),
            'vlm_calls_this_scan':sum(bool(r.scene.get('vlm_called_this_scan')) and not r.cache_hit for r in results),
            'note':'Manual labels may be selected corrections, not a random evaluation set. Counts are not accuracy on unseen images.'}
