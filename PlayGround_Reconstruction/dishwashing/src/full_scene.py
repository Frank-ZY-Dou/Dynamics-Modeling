"""Original kitchen and articulated full-body transfer rendered through the measured camera."""
import bpy, math,sys,time,os,json,random
from pathlib import Path
import numpy as np
from mathutils import Vector, Matrix
from math import cos,sin,pi
args=sys.argv[sys.argv.index('--')+1:]
root=Path(args[0]);out=root/args[1];out.mkdir(exist_ok=True,parents=True)
width=int(args[2]);spp=int(args[3])
todo=[]
for word in args[4:]:
    if ':' in word:todo+=list(range(*map(int,word.split(':'))))
    else:todo.append(int(word))
take=np.load(root/'take.npz'); wat=np.load(root/'wet.npz'); assets=np.load(root/'meshes.npz')
frames=take['robot'];poses=take['objects'];FPS=int(take['fps'])
jet,drop,rim,hit,owner=[wat[k] for k in ('jet','drop','runoff','impact','owner')]
stain=take['stain'];texsize=stain.shape[-1]
count=poses.shape[1]-1
rapid=True
view=os.environ.get("VIEW","phone")
toss=True
camera_data=np.load(root/'pose.npz')
cameras=camera_data['center'] if 'center' in camera_data else camera_data['C'];extrinsic=camera_data['R'];focal=float(camera_data['K'][0,0])
rng=random.Random(93)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc=bpy.context.scene;sc.render.engine='CYCLES';sc.cycles.device='CPU'
sc.cycles.samples=spp;sc.cycles.use_denoising=True;sc.cycles.use_adaptive_sampling=False
sc.cycles.max_bounces=5;sc.cycles.diffuse_bounces=2;sc.cycles.glossy_bounces=3
sc.cycles.transmission_bounces=3;sc.cycles.transparent_max_bounces=5;sc.cycles.sample_clamp_indirect=3
sc.cycles.blur_glossy=.4; sc.cycles.seed=117
sc.render.use_persistent_data=os.environ.get('CACHE_SCENE','0')=='1'; sc.render.resolution_x=width;sc.render.resolution_y=width*3//2;sc.render.resolution_percentage=100
sc.render.resolution_y=width*16//9 if view=='phone' else width*9//16
sc.render.image_settings.file_format="PNG";sc.render.image_settings.color_mode="RGB";sc.render.image_settings.compression=15
sc.view_settings.view_transform='AgX';sc.view_settings.look='AgX - Medium High Contrast';sc.view_settings.exposure=-.895
world=bpy.data.worlds.new("Room");world.use_nodes=True;sc.world=world
bg=world.node_tree.nodes.get("Background");bg.inputs[0].default_value=(.69,.82,.97,1);bg.inputs[1].default_value=.205
def rgb(h):
    return tuple((int(h[i:i+2],16)/255)**2.2 for i in (0,2,4))+(1.,)
def mat(name,h,rough=.36,metal=0,coat=0,bump=None,glow=0):
    m=bpy.data.materials.new(name);m.use_nodes=True; nt=m.node_tree;bs=nt.nodes.get("Principled BSDF")
    bs.inputs['Base Color'].default_value=rgb(h);bs.inputs['Roughness'].default_value=rough;bs.inputs['Metallic'].default_value=metal
    bs.inputs['Coat Weight'].default_value=coat
    bs.inputs['Coat Roughness'].default_value=.09
    if glow:bs.inputs['Emission Color'].default_value=rgb(h);bs.inputs['Emission Strength'].default_value=glow
    if bump:
        t=nt.nodes.new('ShaderNodeTexNoise'); t.inputs['Scale'].default_value=bump[0];t.inputs['Detail'].default_value=3.0
        b=nt.nodes.new('ShaderNodeBump');b.inputs['Strength'].default_value=bump[1];b.inputs['Distance'].default_value=bump[2]
        nt.links.new(t.outputs['Fac'],b.inputs['Height']);nt.links.new(b.outputs[0],bs.inputs['Normal'])
    return m
def link(me,ma,p,name,rounding=0.,smooth=False):
    o=bpy.data.objects.new(name,me);sc.collection.objects.link(o);o.location=p
    if ma:me.materials.append(ma)
    if rounding:
        mod=o.modifiers.new('Soft edges','BEVEL');mod.width=rounding;mod.segments=3;mod.harden_normals=True
        normal=o.modifiers.new('Normals','WEIGHTED_NORMAL');normal.keep_sharp=True
    if smooth:
        for poly in me.polygons:poly.use_smooth=True
    return o
def mesh(v,f,ma,pos,name,bev=0,smooth=False):
    me=bpy.data.meshes.new(name);me.from_pydata(v,[],f);me.update()
    return link(me,ma,pos,name,bev,smooth)
def box(p,size,ma,bev=0,name="panel"):
    a,b,c=np.array(size)/2;v=[(-a,-b,-c),(a,-b,-c),(a,b,-c),(-a,b,-c),(-a,-b,c),(a,-b,c),(a,b,c),(-a,b,c)]
    return mesh(v,[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],ma,p,name,bev)
def pipe(points,r,ma,name='pipe',loop=False):
    cu=bpy.data.curves.new(name,'CURVE');cu.dimensions='3D';cu.resolution_u=1;cu.bevel_depth=r;cu.bevel_resolution=3;cu.use_fill_caps=True
    sp=cu.splines.new('POLY');sp.points.add(len(points)-1)
    for q,p in zip(sp.points,points):q.co=(*p,1.)
    sp.use_cyclic_u=loop
    return link(cu,ma,(0,0,0),name)
def rod(a,b,r,ma):
    return pipe([a,b],r,ma)
def ring(p,r,t,ma,n=60):
    return pipe([(p[0]+r*cos(a*2*pi/n),p[1]+r*sin(a*2*pi/n),p[2]) for a in range(n)],t,ma,'band',True)
def lathe(profile,p,ma,name='porcelain',n=80):
    verts=[(max(.00005,r)*cos(a*2*pi/n),max(.00005,r)*sin(a*2*pi/n),z) for r,z in profile for a in range(n)]
    faces=[(k*n+i,k*n+(i+1)%n,(k+1)*n+(i+1)%n,(k+1)*n+i) for k in range(len(profile)-1) for i in range(n)]
    return mesh(verts,faces,ma,p,name,0,True)
def clone(parent,p,name):
    ob=bpy.data.objects.new(name,parent.data);sc.collection.objects.link(ob);ob.location=p;return ob
def area(p,aim,size,power,col,ratio=1):
    a=bpy.data.lights.new('Softbox','AREA'); a.energy=power;a.shape='RECTANGLE';a.size=size;a.size_y=size*ratio;a.color=col
    l=link(a,None,p,'softbox');l.rotation_euler=(Vector(aim)-Vector(p)).to_track_quat('-Z','Y').to_euler()
def move(o,a):
    o.matrix_world=Matrix.Translation(a[:3])@Matrix(a[3:].reshape(3,3)).to_4x4()
ivory=mat('Fired porcelain','f6f2e6',.16,0,.39)
steel=mat('Brushed steel','a8b4bf',.32,.89,.04,(92,.09,.0004))
polish=mat('Mirror chrome','dbe1e6',.106,.99)
steel2=mat('Deep bowl','84929b',.255,.86,.24)
black=mat('Gaskets','152129',.38,.23)
tile=mat('Glazed tiles','eee9d9',.19,0,.32,(5,.18,.001))
tile2=mat('Porcelain tile','ece6d8',.22,0,.22,(6,.11,.001))
grout=mat('Grout','b9b29d',.68)
rack=mat('Blue polypropylene','015591',.31,.02,.17)
turq=mat('Teal rim','1398a8',.23,.35,.15)
coral=mat('Hot tap','ed5c35',.26,.11)
amber=mat('Remainder','be6527',.33,0,.32,(13,.16,.0009))
# One continuous material. The vertex attribute follows the pores through compression.
def cellulose(name,top,shade):
    m=mat(name,top,.61,0.,.055)
    nt=m.node_tree;n,l=nt.nodes,nt.links
    bs=n.get('Principled BSDF')
    bs.inputs['Coat Roughness'].default_value=.31
    bs.inputs['IOR'].default_value=1.36
    coord=n.new('ShaderNodeAttribute')
    coord.attribute_name='RestMetres'
    grain=n.new('ShaderNodeTexNoise')
    grain.inputs['Scale'].default_value=215.
    grain.inputs['Detail'].default_value=3.1
    grain.inputs['Roughness'].default_value=.73
    l.new(coord.outputs['Vector'],grain.inputs['Vector'])
    # An irregular, branching network of pockets. A separate, coarser
    # field breaks up the pore sizes and the film of water on the ridges.
    cells=n.new('ShaderNodeTexNoise')
    cells.inputs['Scale'].default_value=510.
    cells.inputs['Detail'].default_value=2.4
    cells.inputs['Roughness'].default_value=.64
    cells.inputs['Distortion'].default_value=.24
    l.new(coord.outputs['Vector'],cells.inputs['Vector'])
    holes=n.new('ShaderNodeMapRange')
    holes.inputs['From Min'].default_value=.318
    holes.inputs['From Max'].default_value=.53
    holes.inputs['To Min'].default_value=.12
    holes.inputs['To Max'].default_value=.55
    holes.interpolation_type='SMOOTHERSTEP'
    l.new(cells.outputs['Fac'],holes.inputs['Value'])
    pockets=n.new('ShaderNodeTexVoronoi')
    pockets.inputs['Scale'].default_value=339.
    l.new(coord.outputs['Vector'],pockets.inputs['Vector'])
    voids=n.new('ShaderNodeMapRange')
    voids.inputs['From Min'].default_value=.10
    voids.inputs['From Max'].default_value=.37
    voids.inputs['To Min'].default_value=-.21
    voids.inputs['To Max'].default_value=.11
    voids.interpolation_type='SMOOTHSTEP'
    l.new(pockets.outputs['Distance'],voids.inputs['Value'])
    matrix=n.new('ShaderNodeMath');matrix.operation='MULTIPLY_ADD'
    l.new(grain.outputs['Fac'],matrix.inputs[0])
    matrix.inputs[1].default_value=.5
    l.new(holes.outputs['Result'],matrix.inputs[2])
    density=n.new('ShaderNodeMath');density.operation='ADD'
    l.new(matrix.outputs[0],density.inputs[0])
    l.new(voids.outputs['Result'],density.inputs[1])
    tint=n.new('ShaderNodeMixRGB')
    tint.inputs[1].default_value=rgb(shade);tint.inputs[2].default_value=rgb(top)
    l.new(density.outputs[0],tint.inputs[0])
    levels=n.new('ShaderNodeSeparateXYZ');l.new(coord.outputs['Vector'],levels.inputs[0])
    damp=n.new('ShaderNodeMapRange')
    damp.inputs['From Min'].default_value=-.034
    damp.inputs['From Max'].default_value=.020
    damp.inputs['To Min'].default_value=.38
    damp.inputs['To Max'].default_value=.0
    damp.interpolation_type='SMOOTHSTEP';l.new(levels.outputs['Z'],damp.inputs['Value'])
    hue=n.new('ShaderNodeMixRGB');hue.blend_type='MULTIPLY'
    hue.inputs[2].default_value=(.48,.47,.58,1.)
    l.new(damp.outputs[0],hue.inputs[0]);l.new(tint.outputs[0],hue.inputs[1])
    l.new(hue.outputs[0],bs.inputs['Base Color'])
    bump=n.new('ShaderNodeBump')
    bump.inputs['Strength'].default_value=.71
    bump.inputs['Distance'].default_value=.0011
    l.new(density.outputs[0],bump.inputs['Height'])
    l.new(bump.outputs['Normal'],bs.inputs['Normal'])
    roughness=n.new('ShaderNodeMapRange')
    roughness.inputs['To Min'].default_value=.3
    roughness.inputs['To Max'].default_value=.76
    l.new(grain.outputs['Fac'],roughness.inputs['Value'])
    l.new(roughness.outputs['Result'],bs.inputs['Roughness'])
    return m
sink_chip=mat('Green food scrap','136954',.58,0,.09,(64,.65,.0017))
cell=cellulose('Wet golden foam','d8b643','96671c')
shell=mat('Ceramic white armour','e6e9ec',.235,.24,.42)
alloy=mat('Satin aluminium','939da5',.245,.7,.16)
visor=mat('Obsidian visor','0b192b',.211,.42,.38)
navy=mat('Midnight blue shell','14334a',.315,.52,.30,(86,.061,.00028))
armor=mat('Arm guards','293e52',.39,.53,.16)
trim=mat('Shoulder trim','a5b7bb',.241,.51,.12)
joint=mat('Graphite','1d252b',.335,.46,.24)
pad=mat('Touch pads','16191f',.5,.10)
right_alloy=mat('Warm anodised aluminium','e6d9b5',.29,.42,.15)
glass=mat('Running water','dfecec',.155,.08,.45)
nt=glass.node_tree;bs=nt.nodes.get('Principled BSDF')
bs.inputs['Transmission Weight'].default_value=.42;bs.inputs['IOR'].default_value=1.333
mix=nt.nodes.new('ShaderNodeMixShader');mix.inputs[0].default_value=.24
nt.links.new(bs.outputs[0],mix.inputs[1]);nt.links.new(nt.nodes.new('ShaderNodeBsdfTransparent').outputs[0],mix.inputs[2]);nt.links.new(mix.outputs[0],nt.nodes.get('Material Output').inputs[0])
pool=mat('Water line','a59884',.10,.48,.66,(135,.18,.0025))

# Break up broad, wet reflections on the dish station.
def wet_brush(ma,low,high,freq):
    tree=ma.node_tree
    uv=tree.nodes.new('ShaderNodeTexCoord')
    st=tree.nodes.new('ShaderNodeVectorMath');st.operation='MULTIPLY'
    st.inputs[1].default_value=(.7,.7,1.65)
    tree.links.new(uv.outputs['Object'],st.inputs[0])
    pat=tree.nodes.new('ShaderNodeTexNoise')
    pat.inputs['Scale'].default_value=freq;pat.inputs['Roughness'].default_value=.70;pat.inputs['Detail'].default_value=4
    tree.links.new(st.outputs[0],pat.inputs['Vector'])
    shine=tree.nodes.new('ShaderNodeMapRange')
    shine.inputs['From Min'].default_value=.29;shine.inputs['From Max'].default_value=.71
    shine.inputs['To Min'].default_value=low;shine.inputs['To Max'].default_value=high
    tree.links.new(pat.outputs['Fac'],shine.inputs['Value'])
    tree.links.new(shine.outputs['Result'],tree.nodes.get('Principled BSDF').inputs['Roughness'])
wet_brush(steel,.266,.385,22.)
wet_brush(steel2,.12,.42,24.)
# All set pieces are metric. No background frames are projected onto this set.
rng=random.Random(713)
matte=mat('Long grain steel','827974',.365,.84,.12,(54,.28,.0008))
wet_brush(matte,.315,.426,20.)
wall=mat('Warm plaster','eee9db',.48)
skirt=mat('Brushed trim','c7b8a6',.28,.79,.14)
wood=mat('Ochre nonslip tile','b68253',.51,0,.18,(77,.13,.0009))
ink=mat('Enamel','17181c',.24,.52)
liner=mat('Bin liner','1c1c25',.245,.10,.29,(38,.43,.0027))
green=mat('Dispenser liquid','166f68',.23,0,.37)
paper=mat('Soap label','f6efdc',.32)
label=mat('Label ink','5c3632',.47)
# Align the tile height to the actual sole mesh at the fixed robot base.
ankle=[i for i,n in enumerate(assets['names']) if 'ankle_roll_link' in str(n)]
ground=min(float(np.min(assets['v'+str(i)]@frames[0,i,9:12]+frames[0,i,2])) for i in ankle)
# Back room, floor and tiled walls.
box((0,.56,ground-.029),(4,4,.036),grout)
for i in range(-7,4):
    for j in range(-4,7):
        box((i*.217,j*.215,ground-.0065),(.215,.213,.013),wood,.001)
box((.648,.0,1.12),(.019,4.2,2.48),grout)
box((-.46,1.29,1.07),(3.1,.021,2.37),grout)
box((-.28,0,1.89),(4.0,4.5,.03),wall)
for i in range(-4,7):
    for j in range(2,11):
        box((.635,.037+i*.295,j*.184),(.012,.2937,.1828),tile if rng.random()>.33 else tile2,.00075,'wall tile')
for i in range(-4,3):
    for j in range(2,10):
        box((i*.327,1.279,j*.192),(.326,.013,.191),tile,.0009,'back tile')
for i in range(3):
    a=(-.348+.502*i,.84,1.843)
    rod(a,(a[0],a[1],1.868),.038,polish)
    rod((a[0],a[1],1.838),a,.033,mat('Ceiling light','ffeec7',.1,glow=6))
# The front well has a single fixed, continuous bottom.
bottom=float(take['floor']);rear=float(take['tub']);half=float(take['h'])
pitch=float(take['pitch']);foot=float(take['foot'])
box((.372,.104,.066),(.506,.698,.018),matte,.005)
box((.372,-.243,.345),(.491,.018,.459),matte,.008)
box((.372,-.251,.594),(.509,.023,.042),matte,.003)
box((.37,.316,rear-.017),(.468,.273,.031),steel2,.006)
box((.37,.316,rear-.001),(.464,.270,.002),pool,.0007)
for x,h in [(.127,.585),(.609,.738)]:
    box((x,.106,(h+.076)/2),(.0238,.710,h-.076),matte,.004)
    box((x,.106,h-.004),(.024,.710,.008),polish,.003)
ledge=float(take['ledge'])
if ledge>.5851:
    box((.127,.323,(ledge+.585)/2),(.024,.27,ledge-.585),matte,.004)
    box((.127,.323,ledge-.004),(.024,.27,.008),polish,.003)
for y,h,w in [(-.246,.626,.024),(.173,.639,.018),(.465,.795,.028)]:
    lo=.258 if y>0 else .42
    box((.37,y,(h+lo)/2),(.483,w,h-lo),steel,.006)
    box((.37,y,h-.004),(.489,w+.001,.008),polish,.003)
box((.370,-.036,bottom-.019),(.462,.402,.036),steel,.002)
box((.370,-.036,bottom-.001),(.462,.402,.002),pool,.0006)
box((.617,.226,.659),(.016,.883,.094),matte,.004)
# Chrome mixer and aerator. The spout is the origin of the numerical stream.
for y in [-.073,.16]:
    rod((.629,y,.894),(.613,y,.894),.029,polish)
    rod((.615,y,.894),(.58,y,.894),.012,polish)
    rod((.585,y,.894),(.567,y,.894),.0175,polish)
    rod((.569,y,.894),(.555,y,.894),.014,skirt)
    rod((.556,y,.892),(.552,y,.94),.0058,polish)
    rod((.552,y,.94),(.552,y,.945),.0061,coral if y<.08 else rack)
rod((.581,-.073,.894),(.581,.16,.894),.015,polish)
rod((.581,.033,.894),(.61,.033,.921),.014,polish)
rod((.61,.033,.908),(.61,.033,.961),.009,polish)
rod((.61,.033,.958),(.61,.033,1.024),.008,polish)
# The tap curves out of the image plane. Preserve the measured outlet position.
arc=[(.548+.062*cos(a),.033+.072*(a/pi)**3,1.024+.065*sin(a)) for a in np.linspace(0,pi,60)]
pipe([(.61,.033,.948),*arc,(.486,.105,.977)],.008,polish)
rod((.486,.105,.985),(.486,.105,.968),.0105,polish)
ring((.486,.105,.971),.0106,.00069,black)
# Behind the wall mixer, a second hose with a shallow drip tray.
box((.582,.259,.911),(.09,.052,.012),steel,.003)
box((.575,.256,.917),(.074,.044,.003),steel2,.001)
rod((.61,.305,.915),(.532,.305,.915),.009,polish)
pipe([(.594,.306,.915),(.594,.306,.96)]+[(.541+.053*cos(a),.306,.965+.05*sin(a)) for a in np.linspace(0,pi,50)]+[(.488,.306,.938)],.005,skirt)
pipe([(.563,.271,.906),(.571,.271,.869),(.583,.27,.83),(.588,.257,.772),(.576,.246,.67)],.009,polish)
for y in [.218,.385]:
    rod((.614,y,1.021),(.599,y,1.021),.008,polish)
rod((.599,.218,1.021),(.599,.385,1.021),.005,polish)
# Wall shelf and under-shelf gusset.
box((.529,.164,1.254),(.209,.759,.038),matte,.003)
box((.425,.164,1.266),(.009,.76,.028),matte,.002)
mesh([(.425,-.213,1.236),(.629,-.213,1.236),(.629,-.213,1.063)],[(0,1,2)],matte,(0,0,0),'front brace')
mesh([(.43,.535,1.239),(.623,.535,1.239),(.623,.535,1.112)],[(0,1,2)],steel,(0,0,0),'bracket')
box((.5,.375,1.366),(.118,.135,.184),paper,.016)
box((.497,.306,1.419),(.091,.004,.002),label,.0007)
box((.5,.374,1.309),(.119,.136,.047),green,.012)
box((.464,.357,1.459),(.019,.09,.042),paper,.006)
box((.519,.357,1.459),(.019,.09,.042),paper,.006)
box((.491,.345,1.479),(.072,.066,.016),paper,.006)
rod((.542,.352,1.45),(.542,.352,1.488),.015,ivory)
box((.495,.306,1.37),(.094,.003,.095),paper,.001)
for j in range(10):
    box((.502,.303,1.411-.006*j),(.070 if j<2 else .045+.019*rng.random(),.001,.0028 if j<2 else .0009),label)
for z0 in (1.352,1.378):
    pipe([(.462+.009*cos(a),.302,z0+.011*sin(a)) for a in np.arange(4)*pi/2],.00061,label,'ink',True)
box((.58,.607,1.56),(.08,.075,.365),wall,.013)
# Stainless drain board and wall-mounted pre-rinse arm.
box((.225,.745,.873),(.73,.037,.454),matte,.009)
box((.166,.781,1.104),(.856,.204,.015),skirt,.004)
box((.166,.808,1.124),(.856,.168,.012),steel,.002)
box((.418,.919,1.222),(.432,.232,.028),tile,.006)
rod((.198,.510,.854),(.550,.528,1.116),.0067,polish)
for v in [(.314,.516,.946),(.526,.528,1.088)]:
    rod((v[0],v[1]-.015,v[2]),(v[0],v[1]+.015,v[2]),.021,black)
    rod((v[0],v[1]-.017,v[2]),v,.004,polish)
pipe([(.523,.525,1.085),(.535,.523,1.059),(.558,.505,.993),(.567,.496,.946)],.0072,black)
box((.327,.754,1.151),(.245,.122,.058),rack,.004)
for i in range(17):
    box((.214+i*.0139,.691,1.15),(.0018,.004,.043),turq,.0005)
    rod((.207+i*.0139,.69,1.14),(.227+i*.0139,.69,1.165),.0015,turq)
# Nested porcelain. The lower ring is visible as a plate flips past the camera.
profile=[(.0001,-.0028),(.038,-.0028),(.041,-.0037),(.042,-.0045),(.047,-.0045),(.048,-.0030),(.058,-.002),(.069,-.0007),(.078,.002),(.086,.007),(.0895,.0082),(.09,.0095),(.088,.0105),(.081,.009),(.075,.006),(.062,.003),(.048,.0028),(.0001,.0028)]
prototype=lathe(profile,(.382,0,.544),ivory)
prototype.hide_render=True
# Use ceramic glaze at the edge of the plates and a mottled film in the well.
slop=mat('Diluted broth','e2b16d',.18,0,.46,(52,.06,.00016))
nt=slop.node_tree
bs=nt.nodes.get('Principled BSDF')
uv=nt.nodes.new('ShaderNodeTexCoord')
sep=nt.nodes.new('ShaderNodeVectorMath');sep.operation='MULTIPLY';sep.inputs[1].default_value=(1.,1.,0.)
nt.links.new(uv.outputs['Generated'],sep.inputs[0])
dist=nt.nodes.new('ShaderNodeVectorMath');dist.operation='DISTANCE'
nt.links.new(sep.outputs[0],dist.inputs[0]);dist.inputs[1].default_value=(.515,.493,0.)
texture=nt.nodes.new('ShaderNodeTexNoise');texture.inputs['Scale'].default_value=7.3;texture.inputs['Detail'].default_value=6.;texture.inputs['Roughness'].default_value=.72
nt.links.new(sep.outputs[0],texture.inputs['Vector'])
mathnode=nt.nodes.new('ShaderNodeMath');mathnode.operation='MULTIPLY_ADD'
nt.links.new(texture.outputs['Fac'],mathnode.inputs[0]);mathnode.inputs[1].default_value=.23;mathnode.inputs[2].default_value=-.115
combine=nt.nodes.new('ShaderNodeMath');combine.operation='ADD'
nt.links.new(mathnode.outputs[0],combine.inputs[0]);nt.links.new(dist.outputs['Value'],combine.inputs[1])
palette=nt.nodes.new('ShaderNodeValToRGB')
pal=palette.color_ramp
pal.elements[0].color=rgb('d29850');pal.elements[1].color=rgb('f6f2e6')
for rad,tone in [(.175,'dda35a'),(.31,'e5b566'),(.405,'ebc486'),(.49,'f5ebd9'),(.55,'f6f2e6')]:
    pal.elements.new(rad).color=rgb(tone)
nt.links.new(combine.outputs[0],palette.inputs[0]);nt.links.new(palette.outputs[0],bs.inputs[0])
for x,y,h in [(.25,-.150,bottom+float(take['front'])-.010),(.496,-.150,bottom+.080)]:
    for j in range(round((h-bottom)/.00635)):
        p=clone(prototype,(x+.0018*np.sin(j*.8),y,h-j*.00635),'unwashed')
        p.scale=(.956,.956,.997)
    sauce=lathe([(.079,.0101),(.074,.0076),(.066,.0051),(.048,.0039),(.0001,.0039)],(x,y,h),slop,'sauce')
    sauce.rotation_euler.z=x*11.
    for j in range(3):
        a=rng.uniform(-pi,pi);rho=rng.uniform(.006,.064)
        box((x+rho*cos(a),y+rho*sin(a),h+.0048),(.0015,.0008,.0006),amber)
# The receiver starts empty. All nineteen tossed dishes have free joints.
for x in [.256,.416]:
    for j in range(5):
        a=clone(prototype,(x,.493+j*.04,.865+.009*sin(j)),'drying')
        a.rotation_euler=(1.22+pi+.077*rng.choice([-1,1]),.02,.08*sin(j))
        a.scale=(.925,.925,1.)
box((.329,.579,.762),(.391,.269,.026),rack,.004)
for j in range(2):
    y=.453+j*.26
    for z in [.776,.821]:box((.329,y,z),(.391,.009,.012),rack,.002)
    for i in range(19):
        x=.145+i*.0202
        rod((x-.01,y,.776),(x+.01,y,.821),.0018,rack)
        rod((x+.01,y,.776),(x-.01,y,.821),.0018,rack)
for x in [.138,.519]:
    box((x,.546,.753),(.009,.265,.065),rack,.002)
# Plate cart at the left edge of the frame.
box((-.163,.734,.874),(.535,.39,.024),steel,.006)
for z in [.307,.55,.687]:
    box((-.163,.734,z),(.535,.367,.02),steel,.005)
for x in [-.411,.08]:
    for y in [.565,.89]:rod((x,y,.047),(x,y,.894),.011,polish)
for x,y,n in [(-.33,.644,19),(-.158,.661,23),(.021,.648,13),(-.26,.843,17),(-.075,.841,21)]:
    for j in range(n):
        a=clone(prototype,(x+.002*sin(j*.43),y,.893+j*.0065),'stack')
        a.scale=(.926,.926,.908)
# Creased refuse liner below the counter, in the foreground of the phone shot.
def sack():
    n=220
    verts=[];faces=[]
    for j in range(9):
        for i in range(n):
            a=2*pi*i/n
            r=[.132,.154,.155,.157,.16,.157,.15,.139,.122][j]+.0052*cos(27*a+j*.18)+.0067*sin(19*a)+.0049*cos(43*a+j*.38)+rng.uniform(-.004,.004)
            z=[.035,.228,.282,.412,.438,.452,.462,.425,.18][j]+.014*sin(6*a)+.011*cos(3*a)+rng.uniform(-.007,.007)
            verts.append((.343+r*1.04*cos(a),-.391+r*.884*sin(a),z))
            if j:faces.append(((j-1)*n+i,(j-1)*n+(i+1)%n,j*n+(i+1)%n,j*n+i))
    mesh(verts,faces,liner,(0,0,0),'liner',0,True)
    rod((.352,-.396,.031),(.352,-.396,.34),.12,black)
sack()
# Small carrot peels, greens and rice in the bin and near the drain lip.
peel=mat('Peels','d07a19',.39,.05,.32)
leaf=mat('Chopped greens','608533',.39,0,.15)
rice=mat('Crumbs','f0d695',.46,.0,.14)
for j in range(78):
    a=2*pi*rng.random();r=.101*(rng.random()**.7)
    x=.339+r*cos(a);y=-.388+.92*r*sin(a)
    z=.389-.34*r+rng.uniform(-.019,.007)
    strip=box((x,y,z),(rng.uniform(.009,.054),rng.uniform(.0035,.025),.005),rng.choice([rice,leaf,peel,peel,amber]),.002)
    strip.rotation_euler=(rng.uniform(-.78,.78),rng.uniform(-.65,.65),rng.uniform(-pi,pi))
for i in range(120):
    p=(rng.uniform(.117,.615),rng.uniform(-.259,-.237),.6278)
    if .207<p[0]<.55:continue
    a=box(p,(rng.uniform(.001,.008),.003,.0025),rng.choice([amber,peel,rice,rice,sink_chip]),.0007)
    a.rotation_euler.z=rng.uniform(0,pi)
# The robot geometry comes straight from MuJoCo. Separate servos keep individual fingers articulated.
bot=[]
for j,n in enumerate(assets['names']):
    n=str(n); v=assets['v'+str(j)];faces=assets['f'+str(j)]
    if n.startswith(('l_','r_')):
        ma=polish if 'nail' in n else pad if 'tip_sensor' in n else joint if n.endswith(('mount','wrist','abd','distal')) else alloy
        if n.startswith('r_') and ma==alloy:ma=right_alloy
    elif 'head' in n:ma=visor
    elif 'torso' in n:ma=navy
    elif 'logo' in n:ma=shell
    elif 'shoulder_pitch' in n:ma=trim
    elif any(s in n for s in ('shoulder_yaw','knee','hip_yaw')):ma=armor
    elif any(s in n for s in ('neck','pelvis','logo','waist','wrist','shoulder_roll','ankle','hip_roll','hip_pitch','elbow')):ma=joint
    else:ma=shell
    me=bpy.data.meshes.new(n);me.vertices.add(len(v));me.vertices.foreach_set('co',v.ravel())
    me.loops.add(faces.size);me.loops.foreach_set('vertex_index',faces.astype(np.int32,copy=False).ravel())
    me.polygons.add(len(faces));me.polygons.foreach_set('loop_start',np.arange(0,faces.size,3,dtype='i'))
    me.update();me.polygons.foreach_set('use_smooth',np.ones(len(faces),dtype='?'))
    bot.append(link(me,ma,(0.,0.,0.),n))
# Foot ring and ceramic lip are separate from the thin film of suspended soil.
moving=[]; images=[]
# Render the solver rim, circular underside and bearing foot at the actual stack pitch.
z0=half-pitch
profile=[(.0001,-half),(.039,-half),(.043,-half-.0003),(foot-.006,z0+.0006),(foot-.005,z0),(foot-.002,z0),(foot,z0+.0008),(foot+.001,-half-.0008),(.062,-half),(.084,-half),(.089,-half+.0003),(.090,-half+.001),(.09,half-.0007),(.089,half),(.084,half),(.073,half-.00005),(.062,half-.00014),(.0001,half-.00014)]
for i in range(count):
    m=mat('Glaze '+str(i),'ffffee',.17,0,.40)
    nt=m.node_tree;bs=nt.nodes.get('Principled BSDF')
    uv=nt.nodes.new('ShaderNodeTexCoord');a=nt.nodes.new('ShaderNodeTexImage')
    img=bpy.data.images.new('Surface '+str(i),texsize,texsize,alpha=False,float_buffer=False);img.colorspace_settings.name='Non-Color'
    images.append(a);a.image=img
    nt.links.new(uv.outputs['Generated'],a.inputs[0])
    blend=nt.nodes.new('ShaderNodeMixRGB');blend.inputs[1].default_value=rgb('fffdf5');blend.inputs[2].default_value=rgb('8b3907')
    nt.links.new(a.outputs['Color'],blend.inputs[0]);nt.links.new(blend.outputs[0],bs.inputs[0])
    if toss:
        # The food film scatters the broad highlights on the ceramic glaze.
        blend.inputs[2].default_value=rgb('e2b362')
        ramp=nt.nodes.new('ShaderNodeMapRange')
        ramp.inputs['To Min'].default_value=.165
        ramp.inputs['To Max'].default_value=.32
        nt.links.new(a.outputs['Color'],ramp.inputs['Value'])
        nt.links.new(ramp.outputs[0],bs.inputs['Roughness'])
        m.node_tree.nodes.get('Principled BSDF').inputs['Coat Weight'].default_value=.21
    ob=lathe(profile,(0.,0.,0.),m)
    ob.data.materials.append(ivory)
    for poly in ob.data.polygons:
        if poly.index<80*14:poly.material_index=1
    moving.append(ob)
deform=np.load(root/'shape.npz')
sample=deform['vertices'];rest=deform['reference']
assert np.array_equal(deform['indices'],take['indices']) and len(sample)==len(poses)
sponge=mesh(rest.tolist(),deform['faces'].tolist(),cell,(0,0,0),'Wet sponge',smooth=True)
uv_cell=sponge.data.attributes.new(name='RestMetres',type='FLOAT_VECTOR',domain='POINT')
uv_cell.data.foreach_set('vector',rest.ravel())
sponge.data.update()
# Curved cross sections for the accelerating jet and rim runoff.
def stream(points):
    ob=pipe(points[:,:3],.005,glass,'stream')
    return ob
primary=stream(jet[0]);rivulets=[stream(a) for a in rim[0]]
def stream_update(b,values):
    b.hide_render=not (np.max(values[:,3])>0)
    for point,val in zip(b.data.splines[0].points,values):
        point.co=(*val[:3],1.);point.radius=val[3]/.005
# Narrow reflections from air mixed into the tap stream.
aerated=mat('Aerated water','dff9fd',.16,.16,.25,glow=.15)
filaments=[pipe(jet[0,:,:3],.00049,aerated,'sheen') for i in range(2)]
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2,radius=1)
drip=bpy.context.active_object;drip.name='drop';drip.data.materials.append(glass)
for poly in drip.data.polygons:poly.use_smooth=True
drops=[drip]+[clone(drip,(0.,0.,0.),'splash') for _ in range(drop.shape[1]-1)]
foam=mat('Tiny bubbles','e2f6ff',.185,.09,.68)
bubbles=[]
for k in range(32):
    o=clone(drip,(0,0,0),'air')
    o.material_slots[0].link='OBJECT';o.material_slots[0].material=foam
    bubbles.append(o)
# Preserve the original sink droplets independently of the foam shader.
for _ in range(158*3):rng.random()
for j in range(224):
    x=rng.uniform(.124,.615)
    a=rng.uniform(.00043,.0022)
    if j%3==1:
        d=clone(drip,(x,-.2626,rng.uniform(.575,.61)),'bead')
        d.scale=(a,.46*a,1.2*a)
    elif j%3==2:
        d=clone(drip,(x,rng.uniform(-.255,-.235),.627),'bead')
        d.scale=(a,a,.48*a)
    else:
        d=clone(drip,(.608,rng.uniform(-.22,.372),rng.uniform(.634,.687)),'bead')
        d.scale=(.56*a,a,1.29*a)
for j in range(136):
    x=rng.choice([.134,.612]);y=rng.uniform(-.235,.352)
    d=clone(drip,(x+rng.uniform(-.011,.011),y,.5855 if x<.2 else .7385),'condensation')
    a=rng.uniform(.0008,.0023);d.scale=(a,a,.51*a)
area((-.41,-.22,1.75),(.191,.074,.82),.86,33,(1,.912,.81),.73)
area((.197,.72,1.617),(.23,.042,.726),.91,25,(1.0,.90,.77),.94)
area((.521,-.35,1.138),(.17,.16,.94),.17,2.65,(.938,.91,.89),2.7)
area((-.69,.324,1.347),(.11,.023,.921),.28,10,(.78,.88,1.),2.4)
area((-.31,-.71,.882),(.34,.03,.73),.429,5,(1,.805,.64),2.1)
camdata=bpy.data.cameras.new('Handheld');cam=link(camdata,None,(0,0,0),'CAM');sc.camera=cam
camdata.sensor_fit='VERTICAL';camdata.sensor_height=36;camdata.clip_start=.01
camdata.dof.use_dof=True;camdata.dof.aperture_fstop=7.;camdata.lens=float(focal)*36./1920.
def camera(k):
    q=extrinsic[k].T@np.diag([1.,-1.,-1.])
    cam.matrix_world=Matrix.Translation(cameras[k])@Matrix(q).to_4x4()
    if view!='phone':
        loc,aim,mm={
         'survey':[(.293,.054,1.634),(.371,.157,.588),32.],
         'grip':[(.189,.452,1.102),(.347,.050,.687),35.],
         'side':[(.381,-.806,.850),(.359,.0,.700),36.],
         'pile':[(.935,-.308,.904),(.365,.013,.696),35.],
         'over':[(.210,-.077,1.283),(.355,.093,.677),32.],
         'rim':[(.077,.247,.885),(.367,.039,.732),33.],
         'hands':[(.494,-.540,1.037),(.36,.051,.756),53.],
         'close':[(.12,-.47,1.075),(.362,.043,.751),50.],
         'macro':[(.508,.48,1.132),(.342,.05,.685),35.]
        }[view]
        camdata.sensor_fit='HORIZONTAL';camdata.sensor_width=36.
        camdata.dof.use_dof=False
        camdata.lens=mm
        cam.matrix_world=Matrix.Translation(Vector(loc))@(Vector(aim)-Vector(loc)).to_track_quat('-Z','Y').to_matrix().to_4x4()
    camdata.dof.focus_distance=float(np.linalg.norm(cameras[k]-[.307,.0,.837]))
lastTex=[None]*count
if rapid:
    # The shutter samples actual articulated poses on both sides of the frame.
    sc.render.fps=FPS;sc.render.use_motion_blur=True;sc.render.motion_blur_shutter=.40 if view=='phone' else .080
    dynamic=bot+moving+[sponge]
    for o in dynamic:o.rotation_mode='QUATERNION'
    last_q=[None]*len(dynamic)
    subset=sorted(set(j for i in todo for j in range(max(0,i-2),min(len(frames),i+3))))
    for index in subset:
        for m,(o,row) in enumerate(zip(dynamic,np.vstack([frames[index],poses[index]]))):
            rot=Matrix(row[3:].reshape(3,3)).to_quaternion()
            if last_q[m] is not None and rot.dot(last_q[m])<0:rot.negate()
            last_q[m]=rot.copy()
            o.location=row[:3];o.rotation_quaternion=rot
            o.keyframe_insert(data_path='location',frame=index+1)
            o.keyframe_insert(data_path='rotation_quaternion',frame=index+1)
def update(k):
    sponge.data.vertices.foreach_set('co',sample[k].ravel())
    sponge.data.update()
    if rapid:sc.frame_set(k+1)
    else:
        for o,row in zip(bot,frames[k]):move(o,row)
    for i,o in enumerate(moving):
        current=stain[k,i].tobytes()
        if current==lastTex[i]:continue
        lastTex[i]=current
        pix=np.ones((texsize,texsize,4),dtype=np.float32)
        # Approximate the optical spread of a wet glaze at the grid scale.
        # This symmetric, unit-sum filter affects the shader only. The soil
        # and force ledgers remain at the unsmoothed integration resolution.
        z=stain[k,i].astype('f')
        for axis in (0,1):
            z=(6*z+4*(np.roll(z,-1,axis)+np.roll(z,1,axis))+np.roll(z,-2,axis)+np.roll(z,2,axis))*(1./16.)
        pix[:,:,:3]=np.clip(z[:,:,None]/180.,0,1)
        a=images[i];img=bpy.data.images.new('film_%d_%d'%(i,k),texsize,texsize,alpha=False,float_buffer=False)
        img.colorspace_settings.name='Non-Color';img.pixels.foreach_set(pix.ravel());img.update();a.image=img
    stream_update(primary,jet[k])
    for j,o in enumerate(filaments):
        for h,(point,val) in enumerate(zip(o.data.splines[0].points,jet[k])):
            phase=j*2.68+.67*h-k*.91
            point.co=(*(val[:3]+val[3]*np.array([cos(phase),sin(phase),0])),1.)
            point.radius=.32+.76*(.5+.5*sin(h*.9-k*.86+j))
    for j,o in enumerate(bubbles):
        phase=j*2.40+.15*k
        rho=.003+.013*(((j*31+k*2)%33)/33)
        c=hit[k]+[rho*cos(phase),rho*sin(phase),.0008+.002*abs(sin(j*8+k*.6))]
        a=.00055+.0011*abs(cos(k*.3+4.8*j))
        o.location=c;o.scale=(a,a,a)
    for o,p in zip(rivulets,rim[k]):stream_update(o,p)
    for o,dd in zip(drops,drop[k]):
        o.hide_render=bool(dd[3]<.00001)
        if not o.hide_render:o.location=dd[:3];o.scale=(dd[3],dd[3],dd[3]*1.42)
    camera(k)
    bpy.context.view_layer.update()
for k in todo:
    path=out/f'{k:04}.png'
    if path.is_file() and path.stat().st_size>12000:continue
    t=time.time();update(k);sc.render.filepath=str(path)
    bpy.ops.render.render(write_still=True)
    print('WASH frame',k,'seconds',round(time.time()-t,2),flush=True)
