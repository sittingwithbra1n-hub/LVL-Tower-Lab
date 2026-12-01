"""Ruled, crossed, single-sheet hyperboloid generated from two families of *straight* lines.

For n angular stations, each family connects a bottom node to a top node rotated by
+/- p stations. Successive intersections of these straight generators define ring levels.
This produces n*(2*p+1) nodes, 4*n*p inclined FEM bars and n*(2*p+1) ring bars.
For n=24,p=4 => 216 nodes and 600 bars, matching the user's SCAD topology.
"""
from __future__ import annotations
import numpy as np


def crossed_tower(h=12., rb=6., rt=3., n=24, p=4):
    n=int(n);p=int(p)
    if not (h>0 and rb>0 and rt>0 and rb>=rt and n>=8 and 1<=p<n/2):
        raise ValueError('Проверьте высоту, радиусы, число узлов и шаг образующих.')
    delta=2*np.pi/n
    phi=p*delta
    a=np.array([rb,0.])
    d=rt*np.array([np.cos(phi),np.sin(phi)])-a
    def cross2(x,y):return x[0]*y[1]-x[1]*y[0]
    coords=[]
    level_data=[]
    for k in range(2*p+1):
        theta=k*delta/2
        ray=np.array([np.cos(theta),np.sin(theta)])
        denom=cross2(d,ray)
        if abs(denom)<1e-10:raise ValueError('Невозможно построить пересечения образующих.')
        t=-cross2(a,ray)/denom
        if not -1e-7 <= t <= 1+1e-7:raise ValueError('Не найдены внутренние пересечения образующих.')
        rr=np.linalg.norm(a+t*d)
        z=h*t
        level_data.append((rr,z))
        for i in range(n):
            v=2*np.pi*i/n+theta
            coords.append([rr*np.cos(v),rr*np.sin(v),z])
    bars=[];groups=[]
    # Inclined family +: index i -> i, family -: index i -> i-1 at next layer.
    for k in range(2*p):
        for i in range(n):
            a=k*n+i
            bars.append((a,(k+1)*n+i));groups.append(1)
            bars.append((a,(k+1)*n+(i-1)%n));groups.append(1)
    # Ring members; all intersection rings including ends.
    for k in range(2*p+1):
        for i in range(n):
            bars.append((k*n+i,k*n+(i+1)%n));groups.append(2)
    fixed=np.concatenate([np.arange(i*6,i*6+6) for i in range(n)]).astype(int)
    return np.asarray(coords,float),np.asarray(bars,int),np.asarray(groups,int),fixed,np.asarray(level_data)


def geometric_info(coords):
    xyz=np.asarray(coords)
    zlo,zhi=xyz[:,2].min(),xyz[:,2].max()
    mlo=np.isclose(xyz[:,2],zlo,atol=1e-4)
    mhi=np.isclose(xyz[:,2],zhi,atol=1e-4)
    center=np.mean(xyz[mlo,:2],axis=0)
    rlo=float(np.mean(np.linalg.norm(xyz[mlo,:2]-center,axis=1)))
    rhi=float(np.mean(np.linalg.norm(xyz[mhi,:2]-center,axis=1)))
    return dict(height=float(zhi-zlo),base_radius=rlo,top_radius=rhi,base_nodes=np.flatnonzero(mlo),top_nodes=np.flatnonzero(mhi))
