"""LVL Tower Lab 0.9 -- crossed Shukhov-type lattice, importing SCAD v21 TXT."""
from __future__ import annotations
import csv
import io
import json
from pathlib import Path
import numpy as np
import streamlit as st
from geometry import crossed_tower, geometric_info
from scad_txt import load_scad_txt, summary, wide_base_model
from fem import Material, WindSpec, solve, combined_stress_mpa, WIND_W0_KPA
from tower_graph import make_figure, BAR_PALETTES
from tower_view import tower_plot

st.set_page_config(page_title='LVL Tower Lab — перекрёстная решётка',page_icon='🏗️',layout='wide')
st.markdown('''<style>.block-container{padding-top:1.6rem;max-width:1650px}
[data-testid="stMetricValue"]{font-size:1.45rem}</style>''',unsafe_allow_html=True)
st.title('LVL Tower Lab')
st.caption('Перекрёстная гиперболоидная решётка из LVL · пространственные стержни КЭ 5 · линейный статический МКЭ')

@st.cache_data(show_spinner=False)
def load_scad_bytes(data):
 return load_scad_txt(data)

@st.cache_data(show_spinner=False)
def calculate(coords,bars,groups,fixed,params,wind_params):
 mats={int(k):Material(**v) for k,v in params.items()}
 wind=WindSpec(**wind_params) if wind_params is not None else None
 return solve(coords,bars,fixed,group_ids=groups,materials=mats,wind=wind,self_weight=True)

TASKS={
 'Геометрия и МКЭ':[
  'Две семьи прямолинейных образующих и связанные пересечения решётки',
  'Верифицировать МКЭ сравнением со SCAD по перемещениям, N, My, Mz, Mk',
  'Оценить влияние геометрии ячеек, шага и угла наклона стержней',
  'Учесть эксцентриситеты узлов, соединения и податливость креплений',
  'Добавить геометрическую нелинейность и проверки устойчивости',
  'Реализовать полный нормативный ветер по СП 20, включая пульсационную часть'],
 'Свойства материала':[
  'Учесть ортотропию (анизотропию) упругих характеристик LVL',
  'Разработать модель физической нелинейности LVL при сложном НДС',
  'Учесть различие работы при сжатии и растяжении',
  'Учесть ползучесть, вязкоупругие свойства и длительность нагружения',
  'Учесть скорость нагружения и характер изменения нагрузки во времени',
  'Определить критерии прочности при различных углах к волокнам'],
 'Эксперименты':[
  'Испытать LVL при сжатии вдоль волокон с различными режимами нагрузки',
  'Испытать LVL при растяжении вдоль волокон с различными режимами нагрузки',
  'Испытать LVL при скалывании вдоль волокон',
  'Провести испытания LVL при сжатии под разными углами к волокнам',
  'Провести испытания LVL при растяжении под разными углами к волокнам',
  'Провести испытания LVL при скалывании под разными углами к волокнам',
  'Дополнительно: провести испытания LVL на изгиб',
  'Испытать фрагменты гиперболоидной решётки при сочетаниях конструктивных параметров',
  'Обработать экспериментальные данные, получить зависимости деформаций и прочности'],
 'Итоговые исследования и рекомендации':[
  'Провести параметрические расчёты и построить регрессионные зависимости',
  'Сопоставить результаты численной модели с испытаниями',
  'Подготовить рекомендации по рациональному проектированию LVL-башен с учётом анизотропии и ползучести']}

with st.sidebar:
 st.header('Расчётная схема')
 mode=st.radio('Способ построения',['Параметрическая перекрёстная башня','Загрузить схему из SCAD TXT'],label_visibility='collapsed')
 if mode.startswith('Параметрическая'):
  st.subheader('Геометрия')
  H=st.number_input('Высота H, м',min_value=0.5,max_value=150.,value=12.,step=1.)
  rb=st.number_input('Радиус основания, м',min_value=0.2,max_value=40.,value=6.,step=.5)
  rt=st.number_input('Радиус верха, м',min_value=0.2,max_value=float(rb),value=min(3.,float(rb)),step=.5)
  n=st.select_slider('Узлов по окружности',options=[8,12,16,20,24,28,32,36,40,48],value=24)
  p=st.slider('Шаг образующих по окружности, узлов',min_value=1,max_value=int(n//2)-1,value=min(4,int(n//2)-1))
  st.caption(f'Одна семья идёт на +{p} узла, вторая — на −{p}. Общий поворот конца образующей: ±{360*p/n:.1f}°.')
  coords,bars,groups,fixed,levels=crossed_tower(H,rb,rt,n,p)
  d=np.sqrt(rb**2+rt**2-2*rb*rt*np.cos(2*np.pi*p/n))
  st.metric('Наклон образующих к вертикали',f'{np.degrees(np.arctan2(d,H)):.2f}°')
  group_names={1:'Наклонные образующие',2:'Горизонтальные кольца'}
  default_mats={1:Material(nu=.32),2:Material(nu=.2)}
  source_note='Геометрия строится из двух семей прямолинейных образующих. Узлы возникают в геометрических пересечениях.'
 else:
  uploaded=st.file_uploader('Файл SCAD TXT',type=['txt'])
  if uploaded is None:
   # Keep a complete and valid model visible even before the user uploads a file.
   coords,bars,groups,fixed,levels=crossed_tower()
   default_mats={1:Material(nu=.32),2:Material(nu=.2)}
   group_names={1:'Наклонные образующие',2:'Горизонтальные кольца'}
   st.info('Загрузи новый «схема испр.txt». Пока показан параметрический аналог с параметрами 12 / 6 / 3 м, 24 узла и шаг 4.')
   source_note='Демонстрационная параметрическая схема. Это ещё не импорт файла SCAD.'
  else:
   try: model=load_scad_bytes(uploaded.getvalue())
   except Exception as exc:
    st.error(f'Ошибка импорта SCAD: {exc}');st.stop()
   coords,bars,fixed,flipped=wide_base_model(model)
   groups=model.groups.copy()
   group_names={k:d['name'] for k,d in model.properties.items()}
   default_mats={k:Material(d['b_mm'],d['h_mm'],d['e_mpa'],d['nu'],d['density_kg_m3']) for k,d in model.properties.items()}
   if flipped:
    st.warning('Исходные координаты перевёрнуты, а опоры перенесены на широкое основание. Это изменённая схема.')
   else:st.success('Широкое основание и закрепления импортированы из SCAD без изменения топологии.')
   source_note='Импортировано '+uploaded.name+'. Группы и нумерация конечных элементов сохранены.'
 st.subheader('Характеристики сечения')
 group_materials={}
 for group_id,material in sorted(default_mats.items()):
  with st.expander(f'Группа {group_id}: {group_names.get(group_id,"КЭ")}',expanded=(group_id==1)):
   b=st.number_input('Ширина, мм',min_value=20.,max_value=1000.,value=float(material.b_mm),step=10.,key=f'b_{group_id}')
   hh=st.number_input('Высота, мм',min_value=20.,max_value=1000.,value=float(material.h_mm),step=10.,key=f'h_{group_id}')
   ee=st.number_input('Модуль E, МПа',min_value=100.,max_value=80000.,value=round(float(material.e_mpa),2),step=200.,key=f'E_{group_id}')
   nu=st.number_input('Коэффициент Пуассона',min_value=0.,max_value=.49,value=float(material.nu),step=.02,key=f'nu_{group_id}')
   rho=st.number_input('Плотность, кг/м³',min_value=100.,max_value=1500.,value=float(material.density_kg_m3),step=25.,key=f'rho_{group_id}')
   group_materials[int(group_id)]=dict(b_mm=b,h_mm=hh,e_mpa=ee,nu=nu,density_kg_m3=rho)
 st.subheader('Отображение')
 palette=st.selectbox('Цветовая тема',list(BAR_PALETTES))
 show_grid=st.checkbox('Показать координатную сетку',value=False)
 show_human=st.checkbox('Человек для масштаба (1,70 м)',value=True)
 show_fixed=st.checkbox('Показать закрепления',value=True)
 axes_mode=st.selectbox('Местные оси КЭ',['Выкл','Выбранного КЭ','Всех КЭ'],index=1)

# First node is XY-origin. Only a rigid translation: FEM results are invariant.
coords=np.asarray(coords,float).copy()
coords[:,0]-=coords[0,0];coords[:,1]-=coords[0,1]
props=geometric_info(coords)
if st.session_state.get('selected_id',0)>len(bars):st.session_state.selected_id=0

calc_tab,load_tab,opt_tab,roadmap_tab=st.tabs(['Расчёт','Нагрузки','Подбор сечения','Нужно доработать'])
with load_tab:
 st.subheader('Загружения')
 st.info('Собственный вес учитывается всегда, независимо от переключателей. Здесь можно добавить ветер и включить/отключить только его изображение.')
 wind_on=st.checkbox('Учитывать статический ветер в расчёте',value=False,key='wind_on')
 show_wind=st.checkbox('Показывать условные стрелки ветра',value=True,key='show_wind')
 city=st.selectbox('Город (предварительная подсказка)',options=['Выбрать ветровой район вручную','Москва','Санкт-Петербург','Казань','Новосибирск'])
 suggested={'Москва':'I','Санкт-Петербург':'II','Казань':'II','Новосибирск':'III'}
 region=st.selectbox('Ветровой район — подтвердить по карте СП 20',list(WIND_W0_KPA),index=list(WIND_W0_KPA).index(suggested.get(city,'II')))
 terrain=st.selectbox('Тип местности',list('ABC'),index=1)
 cx=st.number_input('Аэродинамический коэффициент (условный)',min_value=0.,max_value=5.,value=1.4,step=.1)
 azimuth=st.slider('Направление ветра в плане, °',0,355,0,5)
 st.caption('Город даёт только предварительную подсказку. Внешнее давление на продуваемую решётку рассчитывается приближённо; полный ветер по СП 20 (включая пульсации и аэродинамическое затенение) не реализован.')
 st.write(f'Базовое давление выбранного района: **{WIND_W0_KPA[region]:.2f} кПа**.')
 wind_params=dict(region=region,terrain=terrain,cx=cx,azimuth_deg=azimuth) if wind_on else None

try:
 res=calculate(coords,bars,groups,fixed,group_materials,wind_params)
except Exception as exc:
 st.error('Расчёт не выполнен: '+str(exc));st.stop()

with calc_tab:
 st.caption(source_note)
 lcol,rcol=st.columns([1.55,1],gap='large')
 with lcol:
  st.subheader('Пространственная модель')
  selected=int(st.session_state.get('selected_id',0))
  fig=make_figure(res,show_fixed=show_fixed,show_human=show_human,show_grid=show_grid,
                  axes_mode=axes_mode,selected_element=selected,show_wind=wind_on and show_wind,palette=palette)
  picked=tower_plot(fig,key='tower_picker_v09')
  if isinstance(picked,dict) and picked.get('nonce')!=st.session_state.get('last_picked_nonce'):
   st.session_state.last_picked_nonce=picked.get('nonce')
   if picked.get('action')=='select':
    nsel=int(picked.get('element',0))
    if 1<=nsel<=len(bars):st.session_state.selected_id=nsel;st.rerun()
   elif picked.get('action')=='clear':
    st.session_state.selected_id=0;st.rerun()
  st.caption('Нажми на стержень для выбора КЭ; Esc снимает выбор. В плане первый узел имеет координаты (0; 0).')
  selected=st.number_input('Номер конечного элемента (0 — снять выбор)',min_value=0,max_value=len(bars),value=int(st.session_state.get('selected_id',0)),step=1)
  if selected!=st.session_state.get('selected_id',0):st.session_state.selected_id=int(selected);st.rerun()
  with st.expander('Геометрия и типы элементов'):
   st.write(f'Высота **{props["height"]:.3f} м**, радиус основания **{props["base_radius"]:.3f} м**, радиус верхнего кольца **{props["top_radius"]:.3f} м**.')
   st.write(f'**{len(coords)}** узлов, **{len(bars)}** конечных элементов, **{len(np.unique(fixed//6))}** закреплённых узлов.')
   for gid in sorted(group_names):st.write(f'Группа {gid} ({group_names[gid]}): **{np.sum(groups==gid)} КЭ**')
 with rcol:
  st.subheader('Результаты расчёта')
  def nearby(node0):
   incident=np.flatnonzero((bars[:,0]==node0)|(bars[:,1]==node0))+1
   return ', '.join(map(str,incident[:30]))+('…' if len(incident)>30 else '')
  def dis_help(axis):
   u=res['disp'][:,axis]*1000;node=int(np.argmax(np.abs(u)))
   return f'Узел №{node+1}; значение со знаком: {u[node]:+.5f} мм. Координаты: {coords[node,0]:.3f}, {coords[node,1]:.3f}, {coords[node,2]:.3f} м. Примыкающие КЭ: {nearby(node)}.'
  dc=st.columns(3)
  for axis,title,col in zip(range(3),('Деформации по X','Деформации по Y','Деформации по Z'),dc):
   col.metric(title,f'{res["abs_disp_xyz_mm"][axis]:.4f} мм',help=dis_help(axis))
  def elem_help(array,ids,title):
   idx=int(np.argmax(np.abs(array)));return f'{title}: КЭ №{idx+1}, узлы №{bars[idx,0]+1} и №{bars[idx,1]+1}; максимум {array[idx]:.5f}.'
  ea,eb=st.columns(2)
  ea.metric('Собственный вес',f'{res["weight_kn"]:.3f} кН',help='Всегда включён в расчёт; сумма веса всех стержней и колец.')
  eb.metric('Масса стержней',f'{res["mass_t"]:.3f} т')
  ea,eb=st.columns(2)
  ea.metric('Макс. |N|',f'{res["max_axial_kn"]:.3f} кН',help=elem_help(res['axial'],bars,'Макс. |N|'))
  eb.metric('Макс. |Mx| — изгиб',f'{res["max_mx_knm"]:.3f} кН·м',help=elem_help(res['mz'],bars,'Mx (изгиб вокруг местной z₁)'))
  ea,eb=st.columns(2)
  ea.metric('Макс. |My| — изгиб',f'{res["max_my_knm"]:.3f} кН·м',help=elem_help(res['my'],bars,'My (изгиб вокруг местной y₁)'))
  eb.metric('Макс. |Mk| — кручение',f'{res["max_mk_knm"]:.3f} кН·м',help=elem_help(res['mk'],bars,'Mk (кручение вокруг местной x₁)'))
  st.write(f'**Сумма вертикальных реакций:** {res["reactions"][:,2].sum():.4f} кН')
  st.write(f'**Невязка равновесия (Fx, Fy, Fz):** {", ".join(f"{v:.2e}" for v in res["load_balance_error_kn"])} кН')
  if selected:
   idx=selected-1;a,b=bars[idx];ff=res['end_local'][idx]
   st.divider();st.subheader(f'Конечный элемент №{selected}')
   st.caption(f'Группа {groups[idx]} — {group_names.get(int(groups[idx]),"стержни")}; узлы №{a+1} → №{b+1}')
   st.dataframe([{'Узел':a+1,'X, м':coords[a,0],'Y, м':coords[a,1],'Z, м':coords[a,2],
                  'Ux, мм':res['disp'][a,0]*1000,'Uy, мм':res['disp'][a,1]*1000,'Uz, мм':res['disp'][a,2]*1000},
                 {'Узел':b+1,'X, м':coords[b,0],'Y, м':coords[b,1],'Z, м':coords[b,2],
                  'Ux, мм':res['disp'][b,0]*1000,'Uy, мм':res['disp'][b,1]*1000,'Uz, мм':res['disp'][b,2]*1000}],hide_index=True)
   st.dataframe([{'Конец':f'Начало, узел {a+1}','N, кН':ff[0],'Mx, кН·м':ff[5],'My, кН·м':ff[4],'Mk, кН·м':ff[3]},
                 {'Конец':f'Конец, узел {b+1}','N, кН':ff[6],'Mx, кН·м':ff[11],'My, кН·м':ff[10],'Mk, кН·м':ff[9]}],hide_index=True)
   st.caption('Здесь показаны локальные концевые усилия со знаками. Местные оси Python могут отличаться от SCAD.')
   if wind_on:st.write(f'Ветровая нагрузка на этот КЭ (глобальные компоненты): {res["wind_q_global_kn_per_m"][idx].round(5)} кН/м')
 st.divider()
 st.subheader('Экспорт результатов')
 def csv_bytes(rows):
  buf=io.StringIO();w=csv.writer(buf,delimiter=';');w.writerows(rows)
  return ('\ufeff'+buf.getvalue()).encode('utf-8')
 node_rows=[['Узел','X, м','Y, м','Z, м','Ux, мм','Uy, мм','Uz, мм']]
 for i,(c,d) in enumerate(zip(coords,res['disp']),1):node_rows.append([i,*np.round(c,6),*np.round(d[:3]*1000,7)])
 element_rows=[['КЭ','Группа','Начальный узел','Конечный узел','N, кН','Mx на начале','Mx на конце','My на начале','My на конце','Mk на начале','Mk на конце']]
 for i,((a,b),grp,ff,nax) in enumerate(zip(bars,groups,res['end_local'],res['axial']),1):
  element_rows.append([i,int(grp),a+1,b+1,round(float(nax),6),*[round(float(ff[j]),7) for j in (5,11,4,10,3,9)]])
 reactions=[['Узел','Rx кН','Ry кН','Rz кН','Mx кНм','My кНм','Mz кНм']]
 for i in np.unique(fixed//6):reactions.append([int(i+1),*np.round(res['reactions'][i],7)])
 col1,col2,col3=st.columns(3)
 col1.download_button('Перемещения CSV',csv_bytes(node_rows),'lvl_nodes.csv','text/csv')
 col2.download_button('Усилия КЭ CSV',csv_bytes(element_rows),'lvl_elements.csv','text/csv')
 col3.download_button('Опорные реакции CSV',csv_bytes(reactions),'lvl_reactions.csv','text/csv')

with opt_tab:
 st.subheader('Предварительный подбор сечения')
 st.caption('Подбор выполняется в линейной модели по массе, перемещениям и условному напряжению. Без проверки устойчивости, ортотропии, податливости узлов и нормативной несущей способности LVL.')
 limu=st.number_input('Допустимое максимальное перемещение, мм',min_value=.1,max_value=1000.,value=15.,step=1.)
 lims=st.number_input('Условное допускаемое напряжение, МПа',min_value=.1,max_value=100.,value=18.,step=1.)
 widths=st.multiselect('Ширины сечения, мм',[100,125,150,175,200,225,250,300],default=[125,150,175])
 heights=st.multiselect('Высоты сечения, мм',[100,125,150,175,200,225,250,300],default=[125,150,175])
 if st.button('Рассчитать и подобрать',type='primary'):
  results=[]
  if not widths or not heights:st.error('Выбери хотя бы один вариант ширины и высоты.')
  else:
   with st.spinner('Расчёт вариантов сечения'):
    for bb in widths:
     for hh in heights:
      mats={k:Material(bb,hh,v['e_mpa'],v['nu'],v['density_kg_m3']) for k,v in group_materials.items()}
      rr=solve(coords,bars,fixed,group_ids=groups,materials=mats,wind=WindSpec(**wind_params) if wind_on else None)
      stress,_=combined_stress_mpa(rr)
      results.append(dict(b_mm=bb,h_mm=hh,mass_t=round(rr['mass_t'],3),max_displacement_mm=round(rr['max_disp_mm'],4),
                          max_stress_mpa=round(stress,4),acceptable=rr['max_disp_mm']<=limu and stress<=lims))
   st.session_state.optimization=results
 if 'optimization' in st.session_state:
  rows=st.session_state.optimization
  good=sorted((r for r in rows if r['acceptable']),key=lambda r:r['mass_t'])
  if good:st.success(f'Предварительный минимальный по массе вариант: {good[0]["b_mm"]}×{good[0]["h_mm"]} мм, масса {good[0]["mass_t"]:.3f} т.')
  else:st.warning('Среди рассчитанных вариантов нет удовлетворяющих ограничениям.')
  st.dataframe(rows,hide_index=True,use_container_width=True)
  st.caption('При подборе обеим группам временно задаются одинаковые размеры сечения, а E, ν и плотность сохраняются индивидуальными.')

with roadmap_tab:
 st.subheader('Нужно доработать')
 st.caption('Перечень по плану диссертации и программе исследований LVL. Отметки ставятся вручную; они не означают, что проверка в расчётном коде выполнена автоматически.')
 if 'roadmap' not in st.session_state:st.session_state.roadmap={}
 uploaded_state=st.file_uploader('Загрузить ранее сохранённые отметки JSON',type=['json'])
 if uploaded_state and st.button('Восстановить отметки'):
  try:
   values=json.loads(uploaded_state.getvalue().decode('utf-8'))
   valid={task for section in TASKS.values() for task in section}
   st.session_state.roadmap={t:bool(v) for t,v in values.items() if t in valid}
   for t,v in st.session_state.roadmap.items():st.session_state['roadmap_'+str(abs(hash(t)))]=v
   st.rerun()
  except Exception as exc:st.error(str(exc))
 total=sum(len(v) for v in TASKS.values())
 for heading,tasks in TASKS.items():
  with st.expander(heading,expanded=True):
   for item in tasks:
    key='roadmap_'+str(abs(hash(item)))
    old=st.session_state.roadmap.get(item,False)
    if key not in st.session_state:st.session_state[key]=old
    val=st.checkbox(item,key=key)
    st.session_state.roadmap[item]=bool(val)
 done=sum(bool(v) for v in st.session_state.roadmap.values())
 st.progress(done/total,text=f'Отмечено {done} из {total} задач')
 st.download_button('Сохранить отметки · JSON',json.dumps(st.session_state.roadmap,ensure_ascii=False,indent=2).encode('utf-8'),file_name='lvl_tower_roadmap.json',mime='application/json')

st.divider()
st.caption('Исследовательский прототип: линейные пространственные КЭ с жёсткими узлами; LVL сейчас изотропный. Экспериментальная ортотропия, физическая нелинейность, полный нормативный ветер и устойчивость пока не учитываются. Для научной верификации необходимо сопоставить результаты с расчётом SCAD на идентичной схеме.')
