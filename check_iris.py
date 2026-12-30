"""Independent optical check for the 65 x 95 mm R14C JLCEDA art pendant.
Usage: python check_iris.py native.zip native.epro2 outdir
Read-only for both input files. Requires NumPy, Shapely 2 and OpenCV.
Only the JLCEDA one-click Gerber subset used by this project is supported.
XY millimetres measured from the front upper-left, Y downward.
"""
from pathlib import Path
import argparse, base64, hashlib, json, re, zipfile
import numpy as np
import cv2 as cv
import shapely as sh

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def read(z, ext):
    names=[n for n in z.namelist() if n.lower().endswith('.'+ext.lower())]
    require(len(names)==1, 'Missing or ambiguous '+ext)
    data=z.read(names[0])
    require(data, 'Empty '+ext)
    return data

def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()

def unpack_colors(project):
    with zipfile.ZipFile(project) as z:
        require(z.testzip() is None, 'Corrupt epro2')
        rows=read(z,'epru').decode('utf-8-sig').splitlines()
    blobs={}; objects={}
    for row in rows:
        if '||' not in row: continue
        left,right=row.rstrip('|').split('||',1)
        head=json.loads(left)
        if head['type'] not in ('BLOB','OBJ'): continue
        p=json.loads(right)
        if head['type']=='BLOB':
            blobs[head['id']]=p['content']
        elif p['layerId'] in (3,4):
            require(p['layerId'] not in objects, 'Multiple images on same layer')
            objects[p['layerId']]=p
    images=[]
    for side in (3,4):
        o=objects[side]
        reverse=(side==4)!=bool(o['mirror'])
        require(not o['angle'] and abs(o['width']*.0254-65)<.002 and abs(o['height']*.0254-95)<.002, 'Unexpected OBJ dimensions')
        require(abs(o['startX']*.0254-65*reverse)<.002 and abs(o['startY']*.0254)<.002, 'Unexpected OBJ origin')
        url=blobs[o['path'].split(':')[-1]]
        raw=base64.b64decode(url.split(',',1)[1])
        im=cv.imdecode(np.frombuffer(raw,np.uint8),cv.IMREAD_UNCHANGED)
        require(im is not None and im.shape==(3040,2080,4), 'Expected 32 px/mm RGBA')
        images.append(im[:,::-1] if reverse else im)
    return images

def paths(text):
    require('%FSLAX45Y45*%' in text and '%MOMM*%' in text,'Unexpected Gerber units')
    region=False; dark=True; pts=[]; contours=[]
    for line in text.splitlines():
        l=line.strip()
        if not l or l.startswith(('G04','%FS','%MO','%ADD','G75','M02','%TF','%TA','%TD')): continue
        if re.fullmatch(r'(G54)?D\d+\*',l): continue
        if l in ('%LPD*%','%LPC*%'):
            dark=(l=='%LPD*%'); continue
        if l=='G36*':
            require(not region, 'Nested region')
            region=True; continue
        if l=='G37*':
            require(region and pts,'Unmatched G37')
            contours.append(pts)
            geom=sh.Polygon()
            for ring in contours:
                require(len(ring)>=3 and ring[0]==ring[-1],'Non-closed Gerber contour')
                # JLCEDA exports nested holes as zero-width keyhole cut-ins.
                p=sh.Polygon(ring)
                clean=p.buffer(0)
                require(abs(clean.area-p.area)<.00001,'Intersecting contours require manual inspection')
                geom=geom.symmetric_difference(clean)
            yield dark,geom
            pts=[]; contours=[]; region=False; continue
        if l=='G01*': continue
        m=re.fullmatch(r'(?:G01)?X(-?\d+)Y(-?\d+)D0([12])\*',l)
        require(m and region,'Unsupported Gerber command '+l[:90])
        if m[3]=='2' and pts: contours.append(pts);pts=[]
        pts.append((int(m[1])/100000,-int(m[2])/100000))
    require(not region,'Unclosed region')

def geometry(z,ext):
    result=sh.Polygon(); pending=[]
    for dark,poly in paths(read(z,ext).decode('ascii')):
        if dark: pending.append(poly)
        else:
            result=sh.union_all([result,*pending]).difference(poly)
            pending=[]
    result=sh.union_all([result,*pending])
    require(result.is_valid and not result.is_empty, 'Invalid '+ext)
    return result

def measure(geom):
    return {'area_mm2': round(geom.area,7),'bbox_mm':None if geom.is_empty else [round(x,6) for x in geom.bounds]}

def optical_check(package,project,out):
    out.mkdir(parents=True,exist_ok=True)
    top,bot=unpack_colors(project)
    with zipfile.ZipFile(package) as z:
        require(z.testzip() is None,'Corrupt production zip')
        files={e:len(read(z,e)) for e in ('FCTS','FCBS','FCBO','FCBM')}
        outline=read(z,'GKO').decode('ascii')
        require('%FSLAX45Y45*%' in outline and '%MOMM*%' in outline,'Unrecognized board units')
        vertices=np.array(re.findall(r'X(-?\d+)Y(-?\d+)',outline.split('G04 Rect Start')[-1]),float)*[1e-5,-1e-5]
        require(np.allclose(vertices.min(axis=0),[0,0]) and np.allclose(vertices.max(axis=0),[65,95]), 'Wrong board size or origin')
        drill=read(z,'DRL').decode('ascii')
        require(';TYPE=NON_PLATED' in drill and 'METRIC,' in drill,'Missing metric NPTH')
        holes=re.findall(r'^X([-\d.]+)Y([-\d.]+)',drill,re.M)
        require(len(holes)==1 and np.allclose(np.array(holes[0],float),[32.5,-5]) and re.findall(r'^T\d+C([\d.]+)',drill,re.M)==['3.00000'],'Missing 3 mm NPTH or extra drills')
        ct,cb,mt,mb=[geometry(z,x) for x in ('GTL','GBL','GTS','GBS')]
    drill=sh.Point(32.5,5)
    edge=sh.box(2,2,63,93).buffer(2,quad_segs=128)
    # Separate unplated mounting clearance and perimeter from artwork.
    area=edge.buffer(-.4).difference(drill.buffer(2.11,quad_segs=128))
    roi=sh.box(41.5,37.6,44.8,41.8)
    free_top=area.difference(ct); free_bot=area.difference(cb)
    light=free_top.intersection(free_bot)
    win_top=mt.difference(ct); win_bot=mb.difference(cb)
    iris=light.intersection(roi)
    b,g,r,a=cv.split(top)
    blue=(b>170)&(r<60)&(g>70)&(a>0)
    ys,xs=np.nonzero(blue)
    require(len(xs)>0 and xs.min()>=41.5*32 and xs.max()<44.8*32 and ys.min()>=37.6*32 and ys.max()<41.8*32,'Blue art not confined to expected eye')
    # 8x8 sampling per pixel of the 32 pixels/mm color artwork.
    x0,y0,w,h=41,37,4,5
    step=256
    xx=x0+(np.arange(w*step)+.5)/step
    yy=y0+(np.arange(h*step)+.5)/step
    def raster(poly):
        return sh.contains_xy(poly,xx[None,:],yy[:,None])
    def sample(im):
        return im[(yy*32).astype(int)[:,None],(xx*32).astype(int)[None,:]]
    front=sample(top);rear=sample(bot)
    iris_blue=sample(blue)
    front_black=(front[:,:,:3].max(axis=2)<78)&(front[:,:,3]>0)
    back_clear=rear[:,:,3]==0
    back_white=(rear[:,:,:3].min(axis=2)>=220)&~back_clear
    back_block=~(back_clear|back_white)
    lightmap=raster(iris)
    real_window=raster(win_bot)&lightmap
    mm=lambda mask:round(float(np.count_nonzero(mask)/step**2),7)
    back_dark_area=mm(lightmap&back_block)
    color_area=mm(lightmap&iris_blue)
    off_blue=mm(lightmap&~iris_blue)
    gold=ct.intersection(mt).area+cb.intersection(mb).area
    checks={
        'only_iris_in_art_area':light.difference(roi).area<1e-6 and iris.area>0,
        'no_extra_copper_cutouts':all(g.difference(roi).area<1e-6 for g in [free_top,free_bot]),
        'npth_clearance_present':all(drill.distance(g)>1.5 for g in [ct,cb]),
        'front_mask_fully_supported':win_top.area<1e-6,
        'rear_fr4_window_present':win_bot.area>0 and win_bot.difference(roi).area<1e-6,
        'black_ring_0p16mm':win_bot.difference(free_bot).area<1e-5 and abs(free_bot.boundary.distance(win_bot)-.16)<.01,
        'rear_window_spans_light_path':iris.difference(win_bot).area<1e-6,
        'front_copper_cutout_within_rear_cutout':free_top.difference(free_bot).area<1e-6,
        'rear_ink_clear_or_white':back_dark_area==0,
        'blue_iris_has_light_path':color_area>0,
        'pupil_and_eyeliner_opaque':mm(lightmap&front_black)==0,
    }
    report={
      'production':package.name,'project':project.name,'zip_sha256':digest(package),'epro2_sha256':digest(project),
      'convention':'millimetres from upper-left, seen from front. Back OBJ transformed to physical coordinates.',
      'scope':'Public Gerber vectors and EPRO2 embedded BGRA art. FCTS/FCBS/FCBO integrity and presence only. Optical transmission and registration require physical samples.',
      'board_mm':[65,95],'npth_xyz_diameter_mm':[32.5,5,3],'npth_copper_clearance_mm':[round(drill.distance(g)-1.5,6) for g in (ct,cb)],
      'excluded_perimeter_mm':.4,'excluded_mounting_radius_mm':2.11,'color_files_bytes':files,
      'front_cutout':measure(free_top),'rear_cutout':measure(free_bot),'front_mask_without_copper':measure(win_top),'rear_mask_without_copper':measure(win_bot),
      'shared_clear_copper':measure(iris),'shared_clear_copper_outside_eye':measure(light.difference(roi)),
      'front_gold_mm2':ct.intersection(mt).area,'rear_gold_mm2':cb.intersection(mb).area,
      'gold_pct_two_face_avg':100*gold/2/(edge.area-np.pi*1.5**2),
      'image_sampling_per_mm':step, 'blue_mm2':mm(iris_blue),'lit_blue_mm2':color_area,'blue_area_open_pct':round(100*color_area/mm(iris_blue),2),
      'light_path_nonblue_mm2':off_blue,'light_path_front_dark_mm2':mm(lightmap&front_black),
      'light_path_back_white_mm2':mm(lightmap&back_white),'light_path_back_transparent_mm2':mm(lightmap&back_clear),
      'light_path_back_dark_or_color_mm2':back_dark_area, 'light_path_with_rear_mask_open_mm2':mm(real_window),
      'checks':checks,'geometry_checks_passed':all(checks.values())
    }
    text=json.dumps(report,indent=2,ensure_ascii=False)
    (out/'iris-audit.json').write_text(text,encoding='utf-8')
    print(text)
    return all(checks.values())

if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('package',type=Path)
    args.add_argument('project',type=Path)
    args.add_argument('out',type=Path)
    a=args.parse_args()
    raise SystemExit(0 if optical_check(a.package,a.project,a.out) else 1)





