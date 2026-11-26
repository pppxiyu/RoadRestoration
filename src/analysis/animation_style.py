"""Apply the slide-1 flow and speed encodings without changing animation data."""
import csv, html, json, re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]

def exogenous_best_comparison(text):
    """Lock both panels to archived action a without altering scientific arrays."""
    match=re.search(r'data-srcdoc="([\s\S]*?)"',text)
    inner=html.unescape(match[1])
    inner=inner.replace('<h3>Exogenous travel demand</h3>', '<h3>Exogenous travel demand environment</h3>').replace('<h3>Endogenous travel demand</h3>', '<h3>Endogenous travel demand environment</h3>')
    start=inner.index(',D=')+3
    d,n=json.JSONDecoder().raw_decode(inner[start:])
    # Only the flow animation uses neutral roads to distinguish blue vehicles.
    if d['kind']=='latent':
        inner=inner.replace('#89B6D1', '#62676C')
    a=d['actions']['a']
    def mean_time(f):return sum(q*t for u,v,q,t in f['links'])/sum(q for u,v,q,t in f['links'])
    candidates=[(r['total_demand']-l['total_demand'] if d['kind']=='latent' else mean_time(r)-mean_time(l),l['day']) for l,r in zip(a['fixed'],a['response']) if l['day']>=a['completion']]
    d['example_day']=max(candidates)[1]
    inner=inner[:start]+json.dumps(d,separators=(',',':'))+inner[start+n:]
    inner=re.sub(r'<select[^>]*data-action[^>]*>.*?</select>', '', inner, flags=re.S)
    inner=inner.replace(",action=el('[data-action]')", '')
    inner=inner.replace('D.actions[action.value]', "D.actions.a")
    inner=inner.replace('orange?2.2:1.7', 'orange?2.2:2.6')
    trip_items='<span><i class="dot"></i>Other trips</span><span><i class="dot orange"></i>Additional OD trips relative to the left panel</span>'
    if 'class="trip-legend"' not in inner:
        inner=inner.replace(trip_items, '<span class="trip-legend">'+trip_items+'</span>')
    if 'id="paired-legend-layout"' not in inner:
        inner=inner.replace('</head>', '<style id="paired-legend-layout">.viz-row.legend{display:grid;grid-template-columns:220px 280px 245px;justify-content:center;align-items:center;gap:20px;font-size:14px;line-height:1.4}.trip-legend{display:flex;flex-direction:column;gap:7px}.trip-legend>span{display:flex;align-items:flex-start;gap:8px}.trip-legend .dot{flex:0 0 auto;margin-top:5px}.legend>span:last-child{line-height:1.9}</style></head>')
    inner=inner.replace("side?'+'+Math.round(f.positive_demand).toLocaleString('en-US')+' trips/day':", "")
    inner=inner.replace("action.addEventListener('change',()=>{stop();clock=0;draw();});", '')
    return text[:match.start(1)]+html.escape(inner,quote=True)+text[match.end(1):]

def apply_style(text,kind):
    match=re.search(r'data-srcdoc="([\s\S]*?)"',text)
    inner=html.unescape(match[1])
    if 'slide1-network-style' in inner:return text
    speed=kind=='congestion'
    with (ROOT/'data/siouxfalls_toy/network/edges.csv').open() as f:
        t0={str(r['u'])+'_'+str(r['v']):float(r['free_flow_time']) for r in csv.DictReader(f)}
    inner=inner.replace("function drawMap(panel,side,P){", "const speedMode="+str(speed).lower()+",freeTimes="+json.dumps(t0)+";\n"+HELPERS+"\n function drawMap(panel,side,P){")
    start=inner.index('  for(const[id,u,v]of D.edges)',inner.index('function drawMap'))
    end=inner.index('  for(let i=0;i<f.links.length',start)
    inner=inner[:start]+ROADS+inner[end:]
    start=inner.index('  for(const n of D.nodes)',inner.index('function drawMap'))
    end=inner.index('  const cumulative=',start)
    inner=inner[:start]+NODES+inner[end:]
    inner=inner.replace('<h3>Fixed travel demand</h3>','<h3>Exogenous travel demand</h3><div data-quantity-left></div>').replace('<h3>Responsive travel demand</h3>','<h3>Endogenous travel demand</h3><div data-quantity-right></div>')
    scale=('<span>Road speed (% of free-flow speed)<span class="speed-scale"></span><span class="scale-ticks">0 &nbsp; 20 &nbsp; 40 &nbsp; 60 &nbsp; 80 &nbsp; 100</span></span>' if speed else '<span>Road flow (trips/day)<span class="flow-scale"><i style="height:4px"></i>10k <i style="height:11px"></i>30k <i style="height:18px"></i>50k</span></span>')
    inner=inner.replace('<span>Green road: completed repair</span>', '<span>&#10132; Selected road<br><span class="missing-road"></span> Roads without recorded flow</span>')
    inner=inner.replace('<div class="viz-row legend text-small">','<div class="viz-row legend text-small">'+scale)
    css='<style id="slide1-network-style">.panels h3{text-align:center;margin-bottom:4px}.panels [data-quantity-left],.panels [data-quantity-right]{text-align:center;font-size:18px}.legend{display:flex;justify-content:center;align-items:center;gap:20px;flex-wrap:wrap}.speed-scale{display:block;width:220px;height:12px;background:linear-gradient(to right,#A84558,#DCA7AC,#D8E7E5,#299B91);margin-top:5px}.scale-ticks{display:block;text-align:center;font-size:12px}.flow-scale{display:flex;align-items:center;gap:6px;margin-top:6px}.flow-scale i{display:inline-block;width:25px;background:#89B6D1}.missing-road{display:inline-block;width:24px;border-top:1px solid '+('#858B91' if speed else '#89B6D1')+'}</style>'
    inner=inner.replace('</head>',css+'</head>')
    return text[:match.start(1)]+html.escape(inner,quote=True)+text[match.end(1):]

HELPERS=r"""
 function freeTime(u,v){return freeTimes[u+'_'+v]??freeTimes[v+'_'+u];}
 function speedColor(value){const stops=[[168,69,88],[220,167,172],[216,231,229],[41,155,145]],x=Math.max(0,Math.min(1,value))*3,i=Math.min(2,Math.floor(x)),t=x-i;return 'rgb('+stops[i].map((c,j)=>Math.round(c*(1-t)+stops[i+1][j]*t)).join(',')+')';}
"""
ROADS=r"""
  for(const[id,u,v]of D.edges){
   const a=p(u),b=p(v),links=f.links.filter(x=>(x[0]===u&&x[1]===v)||(x[0]===v&&x[1]===u)),q=links.reduce((sum,x)=>sum+x[2],0);
   const speed=q?links.reduce((sum,x)=>sum+x[2]*freeTime(u,v)/x[3],0)/q:0;
   c.beginPath();c.moveTo(...a);c.lineTo(...b);c.setLineDash([]);
   c.strokeStyle=speedMode?(q?speedColor(speed):'#858B91'):'#89B6D1';
   c.lineWidth=links.length?(speedMode?4:.4+q/2800):.6;c.lineCap='round';c.stroke();
  }
"""
NODES=r"""
  for(const n of D.nodes){const a=p(n[0]);c.beginPath();c.arc(...a,3.5,0,Math.PI*2);c.fillStyle='#63727A';c.fill();}
  const a=p(edge[1]),b=p(edge[2]),dx=b[0]-a[0],dy=b[1]-a[1],len=Math.hypot(dx,dy)||1,nx=-dy/len,ny=dx/len,mx=(a[0]+b[0])/2,my=(a[1]+b[1])/2;
  c.save();c.translate(mx+nx*7,my+ny*7);c.rotate(Math.atan2(-ny,-nx));c.fillStyle=P.foreground;c.beginPath();c.moveTo(0,0);c.lineTo(-12,-6);c.lineTo(-12,-2);c.lineTo(-22,-2);c.lineTo(-22,2);c.lineTo(-12,2);c.lineTo(-12,6);c.closePath();c.fill();c.restore();
  const avg=100*f.links.reduce((sum,x)=>sum+x[2]*freeTime(x[0],x[1])/x[3],0)/f.links.reduce((sum,x)=>sum+x[2],0);
  el(side?'[data-quantity-right]':'[data-quantity-left]').textContent='('+(speedMode?avg.toFixed(1)+'% of free-flow speed':Math.round(f.total_demand).toLocaleString('en-US')+' trips/day')+')';
"""
