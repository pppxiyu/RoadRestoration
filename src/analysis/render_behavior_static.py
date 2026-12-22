from pathlib import Path
import argparse, hashlib, html, json, gzip
REPO=Path(__file__).resolve().parents[2]

def mean_time(f):return sum(q*t for u,v,q,t in f['links'])/sum(q for u,v,q,t in f['links'])
def summarize(name, mode, input_dir):
 from src.analysis.render_behavior_cases import select
 d,A,frames=select(name,mode,input_dir)
 left,right=frames
 metric=right['total_demand']-left['total_demand'] if mode=='flow' else mean_time(right)-mean_time(left)
 summary=[{'setting':setting,'road':A['road'],'day':f['day'],'total_demand':f['total_demand'],'positive_demand':f['positive_demand'],'negative_demand':f['negative_demand'],'flow_weighted_mean_link_minutes':mean_time(f)} for setting,f in zip(['fixed','response'],frames)]
 return {'name':name,'state':d['state_id'],'comparison':'same exogenous-best single repair in both environments','selection_metric':'maximum net demand increase' if mode=='flow' else 'maximum increase in flow-weighted mean link travel time','selection_after_both_repairs':True,'metric':metric,'panels':summary,'losses':d['evidence']['branches']}

def main():
 parser=argparse.ArgumentParser(description="Render the two cached behavior-mechanism network examples.")
 parser.add_argument('--section',type=Path,default=REPO/'outputs/experiments/behavior_evidence/paper_analysis')
 parser.add_argument('--output',type=Path,default=None)
 args=parser.parse_args()
 output=args.output or REPO/'.codex/reproductions/behavior_static'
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
 from src.analysis.render_behavior_cases import render
 render(output,support)
 audit=[summarize('additional_flow','flow',support),summarize('additional_congestion','speed',support)]
 (support/'figure_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
 print(json.dumps(audit,indent=2))

if __name__=='__main__':
 main()
