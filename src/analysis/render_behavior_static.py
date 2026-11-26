from pathlib import Path
import argparse, hashlib, html, json,csv,gzip,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
from matplotlib.colors import LinearSegmentedColormap,Normalize
REPO=Path(__file__).resolve().parents[2]
plt.rcParams.update({'font.family':'Arial','font.size':13,'axes.titlesize':18,'figure.facecolor':'white'})
BLUE='#006DB6';ORANGE='#F6AB58';INK='#263238'
roads=list(csv.DictReader((REPO/'data/siouxfalls_toy/network/edges.csv').open()))
t0={tuple(sorted((int(r['u']),int(r['v'])))):float(r['free_flow_time']) for r in roads}
cmap=LinearSegmentedColormap.from_list('speed',['#A84558','#DCA7AC','#D8E7E5','#299B91'])
def mean_time(f):return sum(q*t for u,v,q,t in f['links'])/sum(q for u,v,q,t in f['links'])
def render(name,mode,input_dir,output_dir):
 d=json.loads((input_dir/(name+'.json')).read_text());A=d['actions']['a'];B=A;eligible=[]
 for i,(l,r) in enumerate(zip(A['fixed'],B['response'])):
  if l['day']<max(A['completion'],B['completion']):continue
  metric=r['total_demand']-l['total_demand'] if mode=='flow' else mean_time(r)-mean_time(l)
  eligible.append((metric,i))
 metric,idx=max(eligible);left=A['fixed'][idx];right=B['response'][idx];day=left['day']
 coords=np.array([n[1:] for n in d['nodes']]);span=coords.max(0)-coords.min(0)
 xy=(coords-coords.min(0))/span[1];pos={n[0]:xy[i] for i,n in enumerate(d['nodes'])}
 fig,axs=plt.subplots(1,2,figsize=(11.8,8.4));fig.subplots_adjust(left=.04,right=.96,top=.77,bottom=.22,wspace=-.09)
 axs[0].set_anchor('E');axs[1].set_anchor('W')
 summary=[]
 for j,(ax,f,g,setting) in enumerate(zip(axs,[left,right],[A,B],['fixed','response'])):
  link={tuple(sorted((u,v))):[] for _,u,v in d['edges']}
  for u,v,q,t in f['links']:link[tuple(sorted((u,v)))].append((q,t))
  for eid,u,v in d['edges']:
   a,b=pos[u],pos[v];items=link[tuple(sorted((u,v)))];q=sum(x[0] for x in items)
   if not items:
    ax.plot([a[0],b[0]],[a[1],b[1]],color='#89B6D1' if mode=='flow' else '#858B91',lw=.6,ls='-',zorder=2)
    continue
   if mode=='flow':color='#89B6D1';width=.4+q/2800
   else:
    speed=sum(qi*t0[tuple(sorted((u,v)))]/ti for qi,ti in items)/q if q else 0
    color=cmap(speed) if q else '#B9BEC5';width=4
   ax.plot([a[0],b[0]],[a[1],b[1]],color=color,lw=width,zorder=2,solid_capstyle='round')
  _,u,v=next(e for e in d['edges'] if e[0]==g['road'])
  mid=(pos[u]+pos[v])/2
  direction=pos[v]-pos[u];normal=np.array([-direction[1],direction[0]])/np.linalg.norm(direction)
  ax.annotate('',xy=mid+normal*.008,xytext=mid+normal*.065,arrowprops=dict(arrowstyle='simple,head_length=0.8,head_width=0.65,tail_width=0.18',facecolor=INK,edgecolor='none',linewidth=0,mutation_scale=14,shrinkA=0,shrinkB=0),zorder=8)
  ax.scatter(xy[:,0],xy[:,1],s=34,color='#63727A',edgecolors='none',linewidths=0,zorder=6)
  ax.set_aspect('equal');ax.set_xlim(-.07,span[0]/span[1]+.07);ax.set_ylim(-.05,1.05);ax.axis('off')
  label='exogenous' if j==0 else 'endogenous'
  ax.text(.5,1.09,label.capitalize()+' travel demand\nenvironment',transform=ax.transAxes,ha='center',fontsize=18,linespacing=1.05)
  if mode=='flow':
   quantity=f'{f["total_demand"]:,.0f} trips/day'
  else:
   avg_speed=100*sum(q*t0[tuple(sorted((u,v)))]/t for u,v,q,t in f['links'])/sum(q for u,v,q,t in f['links'])
   quantity=f'{avg_speed:.1f}% of free-flow speed'
  ax.text(.5,1.02,'('+quantity+')',transform=ax.transAxes,ha='center',fontsize=18)
  summary.append({'setting':setting,'road':g['road'],'day':day,'total_demand':f['total_demand'],'positive_demand':f['positive_demand'],'negative_demand':f['negative_demand'],'flow_weighted_mean_link_minutes':mean_time(f)})
 key=fig.add_axes([.52,.13,.23,.075]);key.axis('off');key.set(xlim=(0,1),ylim=(0,1))
 key.annotate('',xy=(.10,.68),xytext=(.01,.68),arrowprops=dict(arrowstyle='simple,head_length=0.8,head_width=0.65,tail_width=0.18',facecolor=INK,edgecolor='none',linewidth=0,mutation_scale=14,shrinkA=0,shrinkB=0))
 key.text(.14,.68,'Selected road',va='center',fontsize=14.5)
 key.plot([.01,.10],[.23,.23],color='#89B6D1' if mode=='flow' else '#858B91',lw=.6)
 key.text(.14,.23,'Roads without recorded flow',va='center',fontsize=14.5)
 if mode=='flow':
  scale=fig.add_axes([.27,.13,.22,.075]);scale.axis('off');scale.set(xlim=(0,1),ylim=(0,1))
  scale.text(.5,.65,'Road flow (trips/day)',ha='center',fontsize=14.5)
  for x,q in zip([.07,.4,.73],[10000,30000,50000]):
   scale.plot([x,x+.12],[.25,.25],color='#89B6D1',lw=.4+q/2800,solid_capstyle='butt')
   scale.text(x+.15,.25,f'{q/1000:g}k',va='center',fontsize=14.5)
 else:
  cax=fig.add_axes([.27,.145,.22,.016])
  cb=fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,100),cmap=cmap),cax=cax,orientation='horizontal')
  cb.set_label('Road speed (% of free-flow speed)',fontsize=14.5,labelpad=5)
  cb.ax.xaxis.set_label_position('top');cb.ax.tick_params(labelsize=10);cb.outline.set_visible(False)
 # Align the visible legend contents, including labels and line thickness.
 fig.canvas.draw()
 def content_box(axis):
  renderer=fig.canvas.get_renderer();boxes=[]
  for artist in list(axis.texts)+list(axis.lines):
   box=artist.get_window_extent(renderer)
   if isinstance(artist,Line2D):
    pad=artist.get_linewidth()*fig.dpi/144
    box=Bbox.from_extents(box.x0-pad,box.y0-pad,box.x1+pad,box.y1+pad)
   boxes.append(box)
  return Bbox.union(boxes)
 left_axis=scale if mode=='flow' else cax
 left_box=content_box(scale) if mode=='flow' else cax.get_tightbbox(fig.canvas.get_renderer())
 right_box=content_box(key)
 dy=(left_box.y0+left_box.y1-right_box.y0-right_box.y1)/2/fig.bbox.height
 kp=key.get_position();key.set_position([kp.x0,kp.y0+dy,kp.width,kp.height])
 fig.canvas.draw()
 right_box=content_box(key)
 union=Bbox.union([left_box,right_box])
 dx=(fig.bbox.width/2-(union.x0+union.x1)/2)/fig.bbox.width
 for axis in (left_axis,key):
  ap=axis.get_position();axis.set_position([ap.x0+dx,ap.y0,ap.width,ap.height])
 fig.savefig(output_dir/(name+'_static.png'),dpi=220,facecolor='white',bbox_inches=Bbox.from_bounds(.14*11.8,.10*8.4,.72*11.8,.79*8.4));plt.close(fig)
 return {'name':name,'state':d['state_id'],'comparison':'same exogenous-best single repair in both environments','selection_metric':'maximum net demand increase' if mode=='flow' else 'maximum increase in flow-weighted mean link travel time','selection_after_both_repairs':True,'metric':metric,'panels':summary,'losses':d['evidence']['branches']}
def main():
 parser=argparse.ArgumentParser(description="Render the two cached behavior-mechanism network examples.")
 parser.add_argument('--section',type=Path,default=REPO/'outputs/sections/1-behavior_effects')
 parser.add_argument('--output',type=Path,default=None)
 args=parser.parse_args()
 output=args.output or args.section
 output.mkdir(parents=True,exist_ok=True)
 support=output/'support/static_networks'
 support.mkdir(parents=True,exist_ok=True)
 sources={}
 for name in ['additional_flow','additional_congestion']:
  source=args.section/(name+'.html')
  text=html.unescape(source.read_text(encoding='utf-8'))
  start=text.index(',D={')+3
  data,_=json.JSONDecoder().raw_decode(text[start:])
  from src import config
  kind='latent' if name=='additional_flow' else 'congestion'
  profile=config.results_profile('behavior_'+kind)
  raw=REPO/profile['experiment']/f'data/visual_{kind}.json.gz'
  measured=json.loads(gzip.decompress(raw.read_bytes()))
  for key,value in measured.items():
   if data.get(key)!=value:raise ValueError(f'Archived replay mismatch: {name}/{key}')
  data.update(measured)
  (support/(name+'.json')).write_text(json.dumps(data),encoding='utf-8')
  sources[name]={'source':str(raw.relative_to(REPO)),'sha256':hashlib.sha256(raw.read_bytes()).hexdigest(),'animation_matches_archived_replay':True}
 (support/'source_audit.json').write_text(json.dumps(sources,indent=2),encoding='utf-8')
 audit=[render('additional_flow','flow',support,output),render('additional_congestion','speed',support,output)]
 (support/'figure_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
 print(json.dumps(audit,indent=2))

if __name__=='__main__':
 main()
