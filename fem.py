"""Linear elastic 3D Euler--Bernoulli frame, prototype for LVL Tower Lab.

Each node: uX,uY,uZ,rX,rY,rZ (six DOF). Units: m, kN, kN*m, MPa.
Two independent isotropic material/section groups are supported. Wind implementation is
an illustrative projected-member pressure model, NOT full СП 20 design verification.
"""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve, MatrixRankWarning
import warnings

GRAVITY=9.80665
WIND_W0_KPA={'Ia':.17,'I':.23,'II':.30,'III':.38,'IV':.48,'V':.60,'VI':.73,'VII':.85}
WIND_HEIGHT_M=np.array([5,10,20,40,60,80,100,150,200,250,300],dtype=float)
WIND_K={
 'A':np.array([.75,1,1.25,1.5,1.7,1.85,2,2.25,2.45,2.65,2.75]),
 'B':np.array([.5,.65,.85,1.1,1.3,1.45,1.6,1.9,2.1,2.3,2.5]),
 'C':np.array([.4,.4,.55,.8,1,1.15,1.25,1.55,1.8,2,2.2])}

def wind_k(z,terrain):
 if terrain not in WIND_K:raise ValueError('Неизвестный тип местности.')
 if z>300:raise ValueError('Ветер выше 300 м не реализован.')
 return float(np.interp(max(float(z),0),WIND_HEIGHT_M,WIND_K[terrain]))

@dataclass(frozen=True)
class WindSpec:
 region:str='II'
 terrain:str='B'
 cx:float=1.4
 azimuth_deg:float=0.
 pressure_multiplier:float=1.
 def valid(self):
  if self.region not in WIND_W0_KPA or self.terrain not in WIND_K or not 0<=self.cx<=5 or self.pressure_multiplier<=0:
   raise ValueError('Недопустимые параметры ветра.')

@dataclass(frozen=True)
class Material:
 b_mm:float=150.
 h_mm:float=150.
 e_mpa:float=12000.
 nu:float=.32
 density_kg_m3:float=500.

def rectangle(m):
 if min(m.b_mm,m.h_mm,m.e_mpa,m.density_kg_m3)<=0 or not -0.95<m.nu<0.5:
  raise ValueError('Недопустимые характеристики сечения.')
 b=m.b_mm/1000;h=m.h_mm/1000;A=b*h
 Iy=b*h**3/12;Iz=h*b**3/12
 big,small=max(b,h),min(b,h)
 J=big*small**3*(1/3-.21*(small/big)*(1-(small/big)**4/12))
 E=m.e_mpa*1000;G=E/(2*(1+m.nu))
 gamma=m.density_kg_m3*GRAVITY/1000
 return dict(A=A,Iy=Iy,Iz=Iz,J=J,E=E,G=G,gamma=gamma,b=b,h=h)

def rotation(x0,x1):
 dr=np.asarray(x1)-np.asarray(x0); l=float(np.linalg.norm(dr))
 if l<1e-10:raise ValueError('Найден стержень нулевой длины.')
 ex=dr/l; reference=np.array([0.,0.,1.])
 if abs(np.dot(ex,reference))>.90:reference=np.array([0.,1.,0.])
 ey=np.cross(reference,ex);ey/=np.linalg.norm(ey);ez=np.cross(ex,ey)
 r=np.array([ex,ey,ez]);t=np.zeros((12,12))
 for off in (0,3,6,9):t[off:off+3,off:off+3]=r
 return r,t,l

def local_stiffness(l,s):
 e,g,a,iy,iz,j=(s[k] for k in ('E','G','A','Iy','Iz','J'))
 k=np.zeros((12,12))
 for q,other,st in ((0,6,e*a/l),(3,9,g*j/l)):
  k[q,q]+=st;k[other,other]+=st;k[q,other]-=st;k[other,q]-=st
 ids=[1,5,7,11]
 kz=e*iz/l**3*np.array([[12,6*l,-12,6*l],[6*l,4*l*l,-6*l,2*l*l],[-12,-6*l,12,-6*l],[6*l,2*l*l,-6*l,4*l*l]])
 k[np.ix_(ids,ids)]+=kz
 ids=[2,4,8,10]
 ky=e*iy/l**3*np.array([[12,-6*l,-12,-6*l],[-6*l,4*l*l,6*l,2*l*l],[-12,6*l,12,6*l],[-6*l,2*l*l,6*l,4*l*l]])
 k[np.ix_(ids,ids)]+=ky
 return k

def distributed_load_local(l,r,qglobal):
 qx,qy,qz=r@np.asarray(qglobal,float)
 f=np.zeros(12)
 f[[0,6]]=qx*l/2
 f[[1,7]]=qy*l/2;f[5],f[11]=qy*l*l/12,-qy*l*l/12
 f[[2,8]]=qz*l/2;f[4],f[10]=-qz*l*l/12,qz*l*l/12
 return f

def solve(coords,bars,fixed,material=Material(),self_weight=True,wind=None,group_ids=None,materials=None):
 xyz=np.asarray(coords,float);bars=np.asarray(bars,int);fixed=np.unique(np.asarray(fixed,int))
 if xyz.ndim!=2 or xyz.shape[1]!=3 or bars.ndim!=2 or bars.shape[1]!=2 or not len(xyz) or not len(bars) or not len(fixed):
  raise ValueError('Нет корректной геометрии, элементов или опор.')
 if bars.min()<0 or bars.max()>=len(xyz) or fixed.min()<0 or fixed.max()>=6*len(xyz):
  raise ValueError('Недопустимый индекс КЭ или опоры.')
 if group_ids is None:group_ids=np.ones(len(bars),int)
 group_ids=np.asarray(group_ids,int)
 if len(group_ids)!=len(bars):raise ValueError('Количество групп не соответствует числу КЭ.')
 if materials is None:materials={int(g):material for g in np.unique(group_ids)}
 sections={g:rectangle(m) for g,m in materials.items()}
 if set(np.unique(group_ids))-set(sections):raise ValueError('Есть группа КЭ без жёсткости.')
 if wind:wind.valid()
 wind_dir=(np.array([np.cos(np.deg2rad(wind.azimuth_deg)),np.sin(np.deg2rad(wind.azimuth_deg)),0.]) if wind else None)
 qwindarr=np.zeros((len(bars),3));fglobal=np.zeros(6*len(xyz));length_total=0.;mass_kg=0.;total_wind=np.zeros(3)
 rows=[];cols=[];vals=[];cache=[];sections_per_element=[];weight=0.
 for idx,(a,b) in enumerate(bars):
  sec=sections[int(group_ids[idx])];r,t,l=rotation(xyz[a],xyz[b]);kl=local_stiffness(l,sec)
  q=np.array([0.,0.,-sec['gamma']*sec['A']]) if self_weight else np.zeros(3)
  if wind:
   midz=(xyz[a,2]+xyz[b,2])/2-xyz[:,2].min()
   ks=wind_k(midz,wind.terrain)
   ratio=np.clip(np.dot(r[0],wind_dir),-1,1)
   sinv=float(np.sqrt(max(0,1-ratio*ratio)))
   qw=WIND_W0_KPA[wind.region]*ks*wind.cx*wind.pressure_multiplier*np.sqrt(sec['A'])*sinv*wind_dir
   qwindarr[idx]=qw;q+=qw;total_wind+=qw*l
  fl=distributed_load_local(l,r,q)
  ke=t.T@kl@t;ff=t.T@fl
  ids=np.r_[np.arange(6*a,6*a+6),np.arange(6*b,6*b+6)]
  rows.extend(np.repeat(ids,12));cols.extend(np.tile(ids,12));vals.extend(ke.ravel());fglobal[ids]+=ff
  cache.append((ids,t,kl,fl,l));sections_per_element.append(sec)
  length_total+=l;mass_kg+=sec['A']*l*materials[int(group_ids[idx])].density_kg_m3
  if self_weight:weight+=sec['gamma']*sec['A']*l
 k=coo_matrix((vals,(rows,cols)),shape=(len(fglobal),len(fglobal))).tocsr()
 free=np.setdiff1d(np.arange(len(fglobal)),fixed)
 u=np.zeros(len(fglobal))
 with warnings.catch_warnings():
  warnings.simplefilter('error',MatrixRankWarning)
  u[free]=spsolve(k[free][:,free],fglobal[free])
 if not np.isfinite(u).all():raise ValueError('Схема геометрически изменяема. Проверьте узлы и опоры.')
 react=np.asarray(k@u-fglobal).reshape(-1,6);disp=u.reshape(-1,6)
 end=[];ax=[];my=[];mz=[];mk=[];stress=[]
 for (ids,t,kl,fl,l),sec in zip(cache,sections_per_element):
  ff=kl@(t@u[ids])-fl
  end.append(ff);ax.append((ff[6]-ff[0])/2)
  my.append(max(abs(ff[4]),abs(ff[10])));mz.append(max(abs(ff[5]),abs(ff[11])));mk.append(max(abs(ff[3]),abs(ff[9])))
  Wy=sec['Iy']/(sec['h']/2);Wz=sec['Iz']/(sec['b']/2)
  stress.append(max(abs(ff[0])/sec['A']+abs(ff[4])/Wy+abs(ff[5])/Wz,
                    abs(ff[6])/sec['A']+abs(ff[10])/Wy+abs(ff[11])/Wz)/1000)
 end=np.asarray(end)
 balancing=np.sum(react[:,:3],axis=0)+total_wind+np.array([0.,0.,-weight])
 return dict(coords=xyz,bars=bars,groups=group_ids,fixed=fixed,disp=disp,
             end_local=end,axial=np.asarray(ax),my=np.asarray(my),mz=np.asarray(mz),mk=np.asarray(mk),
             moments=np.maximum(np.hypot(end[:,4],end[:,5]),np.hypot(end[:,10],end[:,11])),
             reactions=react,weight_kn=weight,weight_applied_kn=weight,
             mass_t=mass_kg/1000,length_m=length_total,
             wind_q_global_kn_per_m=qwindarr,wind_forces_kn=total_wind,
             max_disp_mm=float(np.linalg.norm(disp[:,:3],axis=1).max()*1000),
             abs_disp_xyz_mm=np.abs(disp[:,:3]*1000).max(axis=0),uz_min_mm=float(disp[:,2].min()*1000),
             max_axial_kn=float(np.abs(ax).max()),max_mx_knm=float(np.abs(mz).max()),max_my_knm=float(np.abs(my).max()),
             max_mk_knm=float(np.abs(mk).max()),max_endmoment_knm=float(np.hypot(end[:,[4,10]],end[:,[5,11]]).max()),
             reaction_kn=float(react[:,2].sum()),reaction_balance_error_kn=float(balancing[2]),
             load_balance_error_kn=balancing,material_properties=sections[int(group_ids[0])],
             stress_mpa=np.asarray(stress),max_stress_mpa=float(max(stress)),
             group_sections=sections)

def combined_stress_mpa(res):return float(res['max_stress_mpa']),np.asarray(res['stress_mpa'])
