"""V8.3 conservative three-way focus triage. No filename rules or bokeh requirement.
The thresholds are provisional and require labelled real-photo validation.
"""
import math, statistics

def valid(m, tiles=2):
    n=m.get('score')
    return isinstance(n,(int,float)) and math.isfinite(n) and m.get('tiles',0)>=tiles

def iou(a,b):
    if not a or not b:return 0.
    x,y,X,Y=a;u,v,U,V=b
    z=max(0,min(X,U)-max(x,u))*max(0,min(Y,V)-max(y,v))
    return z/max(1,(X-x)*(Y-y)+(U-u)*(V-v)-z)

def match_faces(r,v):
    regs=v.get('regions',[]);ms=v.get('measurements',[])
    if not r.faces or len(r.boxes)!=r.faces or len(regs)!=r.faces or len(ms)!=r.faces:return None
    matches=[]
    for reg in regs:
        indices=[i for i,b in enumerate(r.boxes) if iou(reg.get('box'),b)>=.25]
        if len(indices)!=1:return None
        matches.append(indices[0])
    if len(set(matches))!=r.faces:return None
    return {i:ms[j] for j,i in enumerate(matches)}

def eye_sets(r):
    out=[[] for _ in range(r.faces)]
    for e in r.eyes:
        try:i=int(e.side.split()[1])-1
        except (ValueError,IndexError):continue
        if 0<=i<len(out):out[i].append(e)
    return out

def whole_soft(scene):
    # Full-frame coverage, not merely the selected face or background. Missing
    # texture is never blur evidence. One strong cell vetoes this fallback.
    m=scene.get('global_focus',[])
    return len(m)==16 and all(valid(x,3) and x['score']<=1.10 for x in m)

def recovered_group_blur(r,v,low):
    """Conservative recovery of one missed face using independent person boxes.
    No eye score is invented. Require unique upper-body associations, agreement
    for every detected face, textured native crops and a very low measured eye.
    """
    s=r.scene; people=s.get('people_boxes',[]); regs=v.get('regions',[]); ms=v.get('measurements',[])
    if (s.get('kind')!='ambiguous' or s.get('missing_people')!=1 or s.get('other_faces')
            or r.faces<2 or len(people)!=r.faces+1 or len(regs)!=len(people)
            or len(ms)!=len(regs) or len(r.boxes)!=r.faces or len(r.native)!=r.faces):return False
    if any(not valid(m,3) or m['score']>1.10 for m in r.native):return False
    if any(not valid(m,4) or m['score']>1.10 for m in ms):return False
    if any(reg.get('label','').lower()!='face' or iou(reg.get('box'),m.get('box'))<.85 for reg,m in zip(regs,ms)):return False
    assigned=[]
    for reg in regs:
        a,b,c,d=reg['box']; cx=(a+c)/2; cy=(b+d)/2
        if c<=a or d<=b:return False
        possible=[]
        for j,(x,y,X,Y) in enumerate(people):
            overlap=max(0,min(c,X)-max(a,x))*max(0,min(d,Y)-max(b,y))/((c-a)*(d-b))
            if x<=cx<=X and y<=cy<=y+.45*(Y-y) and overlap>=.75:possible.append(j)
        if len(possible)!=1:return False
        assigned.append(possible[0])
    if len(set(assigned))!=len(people):return False
    matched=[]
    for box in r.boxes:
        hits=[j for j,reg in enumerate(regs) if iou(box,reg['box'])>=.25]
        if len(hits)!=1:return False
        matched.append(hits[0])
    if len(set(matched))!=r.faces:return False
    scores=[e.score for e in r.eyes if e.score is not None and math.isfinite(e.score)]
    if not scores or max(scores)>=min(low,1.5):return False
    # Additional scene evidence guards against falsely rejecting an intentional
    # sharp foreground prop that was not represented in the face proposals.
    outside=[m['score'] for m in r.background if valid(m,4)]
    global_cells=s.get('global_focus',[])
    if len(outside)<6 or max(outside)>1.20:return False
    if len(global_cells)!=16 or not all(valid(m,3) for m in global_cells):return False
    return max(m['score'] for m in global_cells)<=1.35 and statistics.median(m['score'] for m in global_cells)<=1.20

def decide(r,low,high):
    s=r.scene;v=s.get('vlm');kind=s.get('kind');mode=s.get('ai_mode','Fast')
    def result(status,reason):
        r.status=status;r.reason+='; v8.4 '+reason
    if r.manual_region or r.status=='ERROR':return
    # The full-frame test is independent of the semantic proposal; a low eye
    # score on a bystander cannot trigger it.
    if whole_soft(s) and not any(e.score is not None and e.score>=low for e in r.eyes) and not any(valid(m) and m['score']>1.14 for m in r.native+r.regions+(v or {}).get('measurements',[])):
        result('BLUR','strong whole-frame softness across all 16 textured cells');return
    certain=bool(v and v.get('state')=='ok' and v.get('certain'))
    matched=match_faces(r,v) if certain and v.get('kind') in ('portrait','group') else None
    if certain and v.get('kind')=='group' and matched is None and recovered_group_blur(r,v,low):
        result('BLUR','recovered missing face: every person matched to a soft Qwen face; low measured eye and scene detail corroborate');return
    # Without a VLM call, require independently detected, complete people coverage.
    detector_ok=kind=='people' and not s.get('missing_people') and bool(s.get('people_boxes')) and not s.get('other_faces') and len(s['people_boxes'])==r.faces
    # If model was invoked, an uncertain/mismatched proposal blocks face-only reject.
    face_ok=matched is not None or (v is None and detector_ok)
    if face_ok and r.faces and len(r.native)==r.faces:
        # A detected but unmatched prominent body can be the actual foreground subject.
        coverage_ok=not s.get('missing_people') and kind=='people'
        eyes=eye_sets(r)
        # A missing eye is not a sharp eye. For a verified group, low native
        # detail on every principal face can corroborate blur even when some
        # eyes cannot be scored. Require two independently measurable faces,
        # sufficient textured samples, and agreement of semantic face regions.
        # This cannot be used on an unmatched foreground or uncertain scene.
        if (coverage_ok and matched is not None and r.faces>=2
                and not s.get('other_faces') and len(s.get('people_boxes',[]))==r.faces):
            measured=[[e.score for e in es if e.score is not None and math.isfinite(e.score)] for es in eyes]
            all_scores=[x for es in measured for x in es]
            native_soft=all(valid(m,4) and m['score']<=1.10 for m in r.native)
            semantic_soft=all(valid(m,4) and m['score']<=1.14 for m in matched.values())
            if (sum(bool(es) for es in measured)>=2 and len(all_scores)>=2
                    and max(all_scores)<min(low,2.5) and native_soft and semantic_soft):
                result('BLUR','verified group: all principal faces have low native detail and all measurable eyes are very soft; missing eye scores do not veto corroborated blur');return
        # Missed focus is a separate route: independently corroborated soft
        # principal faces plus much stronger detail outside those face regions.
        # A large VLM box can include hair/clothing and slightly raise its score.
        # Strong outside texture alone is NOT a reason to reject a sharp subject.
        if (coverage_ok and matched is not None and not s.get('other_faces')
                and len(s.get('people_boxes',[]))==r.faces):
            measured=[[e.score for e in es if e.score is not None and math.isfinite(e.score)] for es in eyes]
            principal=[m['score'] for m in r.native if valid(m,4)]
            semantic=[m['score'] for m in matched.values() if valid(m,4)]
            outside=[m['score'] for m in r.background if valid(m,4)]
            if (all(measured) and sum(map(len,measured))>=2
                    and max(x for es in measured for x in es)<min(low,2.5)
                    and len(principal)==len(semantic)==r.faces
                    and max(principal)<=1.10 and max(semantic)<=1.22
                    and statistics.median(semantic)<=1.14 and len(outside)>=3
                    and statistics.median(outside)>=statistics.median(principal)+.14
                    and sum(x>=max(principal)+.25 for x in outside)>=2):
                result('BLUR','corroborated missed focus: every principal face soft, all measurable eyes very soft, stronger detail in multiple outside regions');return
        good=[];bad=[]
        for i,es in enumerate(eyes):
            vals=[e.score for e in es if e.score is not None and math.isfinite(e.score)]
            n=r.native[i];m=matched[i] if matched is not None else n
            # For KEEP every principal face must have positive evidence. Small-eye
            # fallback only when there are no contradictory low eye scores.
            small_group_eye=r.faces>1 and bool(vals) and max((e.width for e in es if e.score is not None),default=999)<=90
            cutoff=high if r.faces==1 else max(low,high*(.50 if small_group_eye else .65))
            strong_eye=bool(vals and max(vals)>=cutoff and valid(n) and n['score']>=1.15 and valid(m) and m['score']>=1.15)
            small=bool(es and not vals and all('too small' in e.reason.lower() for e in es))
            strong_small=small and valid(n,2) and valid(m,2) and n['score']>=1.28 and m['score']>=1.28
            good.append(strong_eye or strong_small)
            # At least two usable eyes per face plus corroborating native detail.
            # A whole group may be rejected if ALL principal faces agree on blur.
            both_low=len(vals)>=2 and max(vals)<min(low,2.0) and valid(n) and n['score']<=1.12 and valid(m) and m['score']<=1.12
            single_low=r.faces==1 and len(vals)==1 and matched is not None and max(vals)<min(low,1.0) and valid(n,4) and n['score']<=1.08 and valid(m,4) and m['score']<=1.08
            bad.append(both_low or single_low)
        if coverage_ok and all(bad):result('BLUR','all verified principal faces show low eye AND native detail');return
        blink=any(x.startswith('Likely both eyes closed') for x in r.flags)
        if coverage_ok and r.faces==1 and blink and r.blink_reject and s.get('face_fraction',0)>=.035:
            result('BLUR','optional closed-eye rejection (not focus blur)');return
        if coverage_ok and all(good) and not (blink and r.blink_review) and not any(x.startswith(('Possible missed focus','Possible motion blur')) for x in r.flags):
            result('SHARP','positive focus evidence for every principal face');return
        result('REVIEW','mixed, missing or borderline principal-face evidence');return
    if certain and v.get('kind')=='detail':
        regs=v.get('regions',[]);ms=v.get('measurements',[])
        if len(regs)==len(ms)==1 and valid(ms[0],4):
            # A separate detected candidate must corroborate the proposed prop/body.
            peers=[m for m in r.regions if valid(m,4) and iou(m.get('box'),regs[0].get('box'))>=.40 and not m.get('label','').startswith(('Center','Face '))]
            if peers and ms[0]['score']>=1.55 and any(m['score']>=1.55 for m in peers):
                result('SHARP','verified detail candidate with strong native edges');return
            if peers and ms[0]['score']<=1.10 and all(m['score']<=1.10 for m in peers):
                result('BLUR','verified detail candidate with corroborated softness');return
    if v is None and kind=='object' and len(r.regions)==1 and valid(r.regions[0],4) and r.regions[0]['score']>=1.55:
        result('SHARP','strong detected object detail');return
    result('REVIEW','primary subject or sharpness not sufficiently verified')
