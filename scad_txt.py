"""Import SCAD 21 TXT examples: rod type 5, S0 section, 1 or more material groups.
Only the observed SCAD text conventions are implemented; unknown records raise errors.
"""
from dataclasses import dataclass
import re
import numpy as np
from geometry import geometric_info

@dataclass
class ScadModel:
    coords:np.ndarray
    bars:np.ndarray
    groups:np.ndarray
    fixed_dofs:np.ndarray
    properties:dict
    description:str


def _section(txt, ident):
    m=re.search(r'\('+str(ident)+r'/(.*?)\)',txt,re.S)
    if m is None:raise ValueError(f'В TXT не найден раздел ({ident}).')
    return m.group(1)


def _range(pattern):
    vals=[]
    for part in str(pattern).split():
        m=re.fullmatch(r'(\d+)-(\d+)',part)
        if m:vals.extend(range(int(m[1]),int(m[2])+1))
        elif part.isdigit():vals.append(int(part))
        else:raise ValueError('Неподдерживаемая последовательность номеров: '+str(pattern))
    return vals


def load_scad_txt(raw:bytes):
    try:src=raw.decode('utf-8-sig')
    except UnicodeError:src=raw.decode('cp1251')
    unit=re.search(r'33;([^/]*)/',src)
    if unit is None or not re.search(r'м\s+1\s+см\s+100\s+Т\s+1',unit.group(1)):
        raise ValueError('Импорт пока рассчитан на TXT SCAD с единицами м, см, тс.')
    entries=[]
    for piece in _section(src,1).split('/'):
        item=piece.strip()
        if not item:continue
        if item.startswith('r '):
            m=re.fullmatch(r'r\s+1\s+(\d+)\s*:\s*(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)',item,re.S)
            if not m or not entries:raise ValueError('Неизвестный формат сжатых КЭ: '+item[:80])
            count=int(m.group(1)); step=list(map(int,m.groups()[1:]))
            if count>100_000:raise ValueError('Слишком много повторов КЭ.')
            for i in range(count):entries.append(tuple(entries[-1][j]+step[j] for j in range(4)))
        else:
            vals=list(map(int,item.split()))
            if len(vals)!=4 or vals[0]!=5:raise ValueError('Поддерживаются только КЭ 5: '+item[:60])
            entries.append(tuple(vals))
    if not entries:raise ValueError('Нет стержневых элементов.')
    raw_e=np.asarray(entries,dtype=int)
    bars=raw_e[:,2:]-1;groups=raw_e[:,1].copy()
    coords=[]
    for piece in _section(src,4).split('/'):
        token=piece.strip()
        if not token:continue
        if token.startswith('r '):
            m=re.fullmatch(r'r\s+1\s+(\d+)\s*:\s*(.+)',token,re.S)
            if not m or not coords:raise ValueError('Неизвестный формат координат: '+token[:60])
            count=int(m[1]); xyz=np.array(list(map(float,m[2].split())),float)
            if xyz.size!=3 or count>100_000:raise ValueError('Недопустимый сжатый список координат.')
            begin=coords[-1].copy()
            for k in range(1,count+1):coords.append(begin+(xyz-begin)*k/count)
        else:
            vals=list(map(float,token.split()))
            if len(vals) not in (1,2,3):raise ValueError('Некорректная запись узла: '+token[:60])
            coords.append(np.asarray(vals+[0.]*(3-len(vals)),float))
    xyz=np.asarray(coords,float)
    if xyz.ndim!=2 or xyz.shape[1]!=3 or bars.min()<0 or bars.max()>=len(xyz):
        raise ValueError('Ошибка в нумерации узлов и КЭ.')
    props={}
    for line in _section(src,3).split('/'):
        line=line.strip()
        if not line:continue
        m=re.match(r'(\d+)\s+S0\s+([\deE+.-]+)\s+([\deE+.-]+)\s+([\deE+.-]+)\s+NU\s+([\deE+.-]+)\s+RO\s+([\deE+.-]+)',line,re.S)
        if not m:raise ValueError('Неподдерживаемая группа жёсткости S0: '+line[:80])
        grp=int(m[1]);e,b,h,nu,rho=map(float,m.groups()[1:])
        name_match=re.search(r'Name\s+"([^\"]+)"',line)
        props[grp]=dict(e_mpa=e*9.80665/1000,b_mm=b*10,h_mm=h*10,nu=nu,
                        density_kg_m3=rho*1000,name=name_match[1].strip() if name_match else f'Группа {grp}')
    if set(groups)-set(props):raise ValueError('Есть КЭ без описания группы жёсткости.')
    fixed=[]
    for line in _section(src,5).split('/'):
        line=line.strip()
        if not line:continue
        m=re.fullmatch(r'(\d+)\s*-\s*(\d+)\s*:\s*(.+)',line,re.S)
        if not m:raise ValueError('Неизвестное закрепление: '+line)
        first,last=int(m[1]),int(m[2]); rhs=m[3].strip()
        mrep=re.fullmatch(r'(\d+)\s+r\s+(\d+)\s+(\d+)',rhs)
        if mrep:
            start,end,step=map(int,mrep.groups());nodes=list(range(start,end+1,step))
        else:nodes=_range(rhs)
        if not 1<=first<=last<=6 or min(nodes)<1 or max(nodes)>len(xyz):raise ValueError('Недопустимые связи.')
        for nd in nodes:
            for d in range(first,last+1):fixed.append(6*(nd-1)+d-1)
    if not fixed:raise ValueError('Связи отсутствуют.')
    # The observed SCAD source contains one self-weight load, but different
    # description labels and an extra group prefix in range specifications.
    sec6=_section(src,6);sec7=_section(src,7)
    if not re.search(r'96\s+3\s+Load=1',sec7):
        raise ValueError('Нет распознанного загружения от собственного веса.')
    if not re.search(r'1-\s*'+str(len(bars))+r'\b',sec7):
        raise ValueError('Самовес не подтверждён на всех элементах: проверьте загружение в SCAD.')
    return ScadModel(xyz,bars,groups,np.unique(np.asarray(fixed,int)),props,description='SCAD TXT, группы жёсткости сохранены')


def summary(model):
    info=geometric_info(model.coords)
    fixed_nodes=np.unique(model.fixed_dofs//6)
    info.update(nodes=len(model.coords),elements=len(model.bars),
                groups={int(k):int(np.count_nonzero(model.groups==k)) for k in np.unique(model.groups)},
                fixed_nodes=len(fixed_nodes),
                fixed_bottom=int(np.isin(fixed_nodes,info['base_nodes']).sum()))
    return info


def wide_base_model(model):
    """Use SCAD geometry and original supports if already wide at bottom.
    Otherwise reverse Z and move all six constraints to the wide contour (explicit modification).
    """
    coords=model.coords.copy();info=geometric_info(coords)
    flipped=info['base_radius']<info['top_radius']
    if flipped:
        lo,hi=float(coords[:,2].min()),float(coords[:,2].max())
        coords[:,2]=lo+hi-coords[:,2]
        low=np.flatnonzero(np.isclose(coords[:,2],coords[:,2].min(),atol=1e-5))
        fixed=np.concatenate([np.arange(i*6,i*6+6) for i in low]).astype(int)
    else:
        coords[:,2]-=coords[:,2].min();fixed=model.fixed_dofs.copy()
    return coords,model.bars.copy(),fixed,flipped
