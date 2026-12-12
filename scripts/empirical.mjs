// Offline, historical research only. No account, order placement or live trading integration.
import { readFile, writeFile, mkdir } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
const root=resolve(dirname(fileURLToPath(import.meta.url)),"..");
const data=resolve(root,"data/empirical/polymarket_5m_20260615.json");
const output=resolve(root,"results/empirical/pilot.json");
const upstream="https://raw.githubusercontent.com/marketlenstrade/polymarket-historical-data/6eb9b8efda545eddafb2a8f75acb4bcbca6db019/bitcoin-5m-15m-hourly-2026-06-15/";
function csv(text) {
  const rows=[]; let row=[], field="", quoted=false;
  for(let i=0;i<text.length;i++){const c=text[i];if(c==='"'){if(quoted&&text[i+1]==='"'){field+='"';i++;}else quoted=!quoted;}else if(c===','&&!quoted){row.push(field);field="";}else if(c==='\n'&&!quoted){row.push(field.replace(/\r$/,""));rows.push(row);row=[];field="";}else field+=c;}
  if(field||row.length){row.push(field.replace(/\r$/,""));rows.push(row);}
  const header=rows.shift();return rows.filter(r=>r.length===header.length).map(r=>Object.fromEntries(header.map((h,i)=>[h,r[i]])));
}

function buildPanel(marketsText,quotesText){
  const start=Date.parse("2026-06-15T00:00:00Z"), end=start+86400000, stages=[60000,120000,180000], maxAge=45000;
  const markets=csv(marketsText).filter(r=>r.series==="btc-up-or-down-5m"&&Date.parse(r.open_time)>=start&&Date.parse(r.open_time)<end);
  const quotes=new Map();for(const r of csv(quotesText)){if(!quotes.has(r.market_id))quotes.set(r.market_id,[]);quotes.get(r.market_id).push(r);}
  const rows=markets.map(m=>{
    const open=Date.parse(m.open_time), close=Date.parse(m.close_time), resolved=Date.parse(m.resolved_at);
    if(close-open!==300000||!(resolved>=close)||m.outcomes!=="Up|Down"||!["Up","Down"].includes(m.winning_outcome))throw Error("Unexpected contract metadata: "+m.market_id);
    const all=(quotes.get(m.market_id)||[]).sort((a,b)=>Number(a.t_ms)-Number(b.t_ms));
    const q=stages.map(offset=>{
      const t=open+offset, latest=all.filter(x=>Number(x.t_ms)>=open&&Number(x.t_ms)<=t).at(-1);
      if(!latest||t-Number(latest.t_ms)>maxAge||!latest.best_bid||!latest.best_ask)return null;
      const bid=Number(latest.best_bid),ask=Number(latest.best_ask);
      if(!(bid>=0&&ask>0&&ask<=1&&bid<=ask))return null;
      return [Number(latest.t_ms),bid,ask];
    });
    return {id:m.market_id,open,close,resolved,y:Number(m.winning_outcome==="Up"),q};
  }).sort((a,b)=>a.open-b.open);
  if(new Set(rows.map(r=>r.open)).size!==rows.length)throw Error("Duplicate 5-minute opening");
  return rows;
}

function split(rows){
 const day=Date.parse("2026-06-15T00:00:00Z"), a=day+12*3600000,b=day+18*3600000;
 return {train:rows.filter(r=>r.open<a&&r.resolved<a),validation:rows.filter(r=>r.open>=a&&r.open<b&&r.resolved<b),test:rows.filter(r=>r.open>=b),embargo:rows.filter(r=>(r.open<a&&r.resolved>=a)||(r.open>=a&&r.open<b&&r.resolved>=b)).length};
}

function midpoint(q){return (q[1]+q[2])/2;}

function bucket(q){return Math.min(4,Math.floor(midpoint(q)*5));}

function available(r,t){return r.q.slice(0,t+1).every(q=>q!==null);}

function average(v){return v.length?v.reduce((a,b)=>a+b,0)/v.length:0;}

function fit(train,charge,waitCost){
 const cells=Array.from({length:3},()=>Array.from({length:5},()=>({n:0,p:null,continuation:null,myopic:null})));
 for(let t=2;t>=0;t--)for(let k=0;k<5;k++){
  const group=train.filter(r=>available(r,t)&&bucket(r.q[t])===k), n=group.length;
  if(!n)continue;
  const p=(group.reduce((a,r)=>a+r.y,0)+20*average(group.map(r=>midpoint(r.q[t]))))/(n+20);
  cells[t][k]={n,p,continuation:null,myopic:null};
  if(t<2){
   const next=group.map(r=>available(r,t+1)?value(cells,r.q[t+1],t+1,charge,true):0);
   const nextStop=group.map(r=>available(r,t+1)?value(cells,r.q[t+1],t+1,charge,false):0);
   cells[t][k].continuation=average(next)-waitCost;
   cells[t][k].myopic=average(nextStop)-waitCost;
  }
 }
 return cells;
}

function value(cells,q,t,charge,full){
 const c=cells[t][bucket(q)], p=c.p??midpoint(q), g=p-q[2]-charge;
 return Math.max(0,g,full?(c.continuation??-Infinity):-Infinity);
}

function action(cells,q,t,charge,mode){
 const c=cells[t][bucket(q)], p=c.p??midpoint(q), g=p-q[2]-charge;
 if(mode==="abstain")return "abstain";
 if(mode.startsWith("fixed")){const target=Number(mode.at(-1));if(t<target)return "wait";return g>0?"enter":"abstain";}
 const continuation=mode==="dp"?c.continuation:mode==="myopic"?c.myopic:null;
 if(t<2&&continuation!==null&&continuation>Math.max(0,g)+1e-12)return "wait";
 return g>0?"enter":"abstain";
}

function replay(rows,cells,charge,waitCost,mode){
 return rows.map(r=>{
  let payoff=0,entered=false,expired=false,waits=0,entryStage=null;
  for(let t=0;t<3;t++){
   const q=r.q[t];if(!q){expired=true;break;}
   const a=action(cells,q,t,charge,mode);
   if(a==="enter"){payoff+=r.y-q[2]-charge;entered=true;entryStage=t;break;}
   if(a==="abstain")break;
   if(t===2)throw Error("Wait after last stage");
   waits++;payoff-=waitCost;
  }
  return {id:r.id,open:r.open,payoff,entered,expired,waits,entryStage};
 });
}

function metrics(v){return {n:v.length,mean:average(v.map(x=>x.payoff)),total:v.reduce((a,x)=>a+x.payoff,0),entered:v.filter(x=>x.entered).length,expired:v.filter(x=>x.expired).length,meanWaits:average(v.map(x=>x.waits)),sd:Math.sqrt(average(v.map(x=>(x.payoff-average(v.map(z=>z.payoff)))**2)))};}

function blockInterval(a,b){
 const by=new Map();for(let i=0;i<a.length;i++){if(a[i].id!==b[i].id)throw Error("Unpaired");const k=Math.floor(a[i].open/1800000);if(!by.has(k))by.set(k,[]);by.get(k).push(a[i].payoff-b[i].payoff);}
 const blocks=[...by.values()];let seed=20261212;const rnd=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;};
 const draws=[];for(let i=0;i<2000;i++){const v=[];for(let j=0;j<blocks.length;j++)v.push(...blocks[Math.floor(rnd()*blocks.length)]);draws.push(average(v));}draws.sort((x,y)=>x-y);
 return {blocks:blocks.length,lo:draws[49],hi:draws[1949],mean:average(a.map((x,i)=>x.payoff-b[i].payoff))};
}

function evaluateStudy(rows){
 const s=split(rows), policies=["abstain","fixed0","fixed1","fixed2","myopic","dp"];
 if(Math.min(s.train.length,s.validation.length,s.test.length)<20)throw Error("Insufficient split");
 const calibration=Array.from({length:3},(_,t)=>{
  const cells=fit(s.train,0,0), sample=s.test.filter(r=>available(r,t));
  return {stage:t,n:sample.length,marketBrier:average(sample.map(r=>(midpoint(r.q[t])-r.y)**2)),modelBrier:average(sample.map(r=>((cells[t][bucket(r.q[t])].p??midpoint(r.q[t]))-r.y)**2))};
 });
 const scenarios=[];
 for(const charge of [0,.01,.02,.05])for(const waitCost of [0,.0025]){
  const cells=fit(s.train,charge,waitCost);
  const val=Object.fromEntries(policies.map(p=>[p,metrics(replay(s.validation,cells,charge,waitCost,p))]));
  const baseline=policies.filter(p=>p!=="dp").sort((a,b)=>val[b].mean-val[a].mean)[0];
  const series=Object.fromEntries(policies.map(p=>[p,replay(s.test,cells,charge,waitCost,p)]));
  scenarios.push({charge,waitCost,baseline,validation:val,test:Object.fromEntries(policies.map(p=>[p,metrics(series[p])])),paired:blockInterval(series.dp,series[baseline]),trainingCellCounts:cells.map(row=>row.map(c=>c.n))});
 }
 return {scope:"Historical one-day quote replay; hypothetical charges, no fill claim",contracts:rows.length,split:{train:s.train.length,validation:s.validation.length,test:s.test.length,embargo:s.embargo},coverage:Object.fromEntries(["train","validation","test"].map(k=>[k,[0,1,2].map(t=>s[k].filter(r=>available(r,t)).length)])),calibration,scenarios};
}

function validate(rows){
 if(rows.length!==288)throw Error("Expected complete 5-minute schedule");
 for(const r of rows)for(let t=0;t<3;t++){const q=r.q[t];if(q){const anchor=r.open+(t+1)*60000;if(!(q[0]<=anchor&&q[0]>=anchor-45000&&q[0]>=r.open&&q[0]<r.close))throw Error("Point-in-time violation");}}
 const s=split(rows);if(Math.max(...s.train.map(r=>r.resolved))>=Math.min(...s.validation.map(r=>r.open)))throw Error("Training label leak");
 if(Math.max(...s.validation.map(r=>r.resolved))>=Math.min(...s.test.map(r=>r.open)))throw Error("Validation label leak");
 const cells=fit(s.train,.01,0), test=s.test, flipped=test.map(r=>({...r,y:1-r.y}));
 const first=replay(test,cells,.01,0,"dp"), second=replay(flipped,cells,.01,0,"dp");
 if(first.some((r,i)=>r.entered!==second[i].entered||r.entryStage!==second[i].entryStage||r.waits!==second[i].waits))throw Error("Outcome leakage");
 if(cells[2].some(c=>c.continuation!==null))throw Error("Invalid terminal continuation");
 if(replay(test,cells,.01,0,"abstain").some(r=>r.payoff!==0))throw Error("Abstention payoff");
 const missing={...test[0],q:[null,test[0].q[1],test[0].q[2]]};if(!replay([missing],cells,.01,0,"fixed2")[0].expired)throw Error("Missing observation not terminal");
 return "6 invariant checks passed";
}
function externalStudy(june, october){
 const s=split(june), policies=["abstain","fixed0","fixed1","fixed2","myopic","dp"];
 if(october.length!==862)throw Error("Expected 862 external markets");
 const sorted=[...october].sort((a,b)=>a.open-b.open);
 if(sorted.some((r,i)=>r.open<=Math.max(...june.map(x=>x.close))||(i>0&&r.open<sorted[i-1].close)||!([0,1].includes(r.y))))throw Error("External sample overlaps or invalid label");
 for(const r of sorted)for(let t=0;t<3;t++){const q=r.q[t],anchor=r.open+(t+1)*60000;if(q&&!(q[0]+250<=anchor&&q[0]>=anchor-45000&&q[1]>=0&&q[1]<q[2]&&q[2]<=1))throw Error("External quote violation");}
 const calibration=[0,1,2].map(t=>{
  const cells=fit(s.train,0,0), v=sorted.filter(r=>available(r,t));
  return {stage:t,n:v.length,marketBrier:average(v.map(r=>(midpoint(r.q[t])-r.y)**2)),modelBrier:average(v.map(r=>((cells[t][bucket(r.q[t])].p??midpoint(r.q[t]))-r.y)**2))};
 });
 const scenarios=[];
 for(const charge of [0,.01,.02,.05])for(const waitCost of [0,.0025]){
  const cells=fit(s.train,charge,waitCost);
  const validation=Object.fromEntries(policies.map(p=>[p,metrics(replay(s.validation,cells,charge,waitCost,p))]));
  const baseline=policies.filter(p=>p!=="dp").sort((a,b)=>validation[b].mean-validation[a].mean)[0];
  const series=Object.fromEntries(policies.map(p=>[p,replay(sorted,cells,charge,waitCost,p)]));
  const dayKeys=[...new Set(sorted.map(r=>new Date(r.open).toISOString().slice(0,10)))];
  const daily=dayKeys.map(day=>({day,n:series.dp.filter(r=>new Date(r.open).toISOString().startsWith(day)).length,dp:average(series.dp.filter(r=>new Date(r.open).toISOString().startsWith(day)).map(r=>r.payoff)),baseline:average(series[baseline].filter(r=>new Date(r.open).toISOString().startsWith(day)).map(r=>r.payoff))}));
  scenarios.push({charge,waitCost,baseline,test:Object.fromEntries(policies.map(p=>[p,metrics(series[p])])),paired:blockInterval(series.dp,series[baseline]),daily});
 }
 return {scope:"Frozen June model; independent October provider and dates; hypothetical quote-replay only",contracts:sorted.length,firstOpen:new Date(sorted[0].open).toISOString(),lastClose:new Date(sorted.at(-1).close).toISOString(),coverage:[0,1,2].map(t=>sorted.filter(r=>available(r,t)).length),calibration,scenarios};
}

async function main(){
 if(process.argv.includes("--refresh")){
   const fetchText=async name=>{const r=await fetch(upstream+name);if(!r.ok)throw Error(name+": "+r.status);return r.text();};
   const rows=buildPanel(await fetchText("markets.csv"),await fetchText("snapshots.csv"));
   validate(rows);await mkdir(dirname(data),{recursive:true});await writeFile(data,JSON.stringify(rows)+"\n");
 }
 const rows=JSON.parse(await readFile(data,"utf8"));
 console.log(validate(rows));
 const externalIndex=process.argv.indexOf("--holdout");
 if(externalIndex>=0){
   const other=JSON.parse(await readFile(process.argv[externalIndex+1],"utf8"));
   const result=externalStudy(rows,other);
   const externalOutput=resolve(root,"results/empirical/external_holdout.json");
   await mkdir(dirname(externalOutput),{recursive:true});await writeFile(externalOutput,JSON.stringify(result,null,2)+"\n");
   console.log("EXTERNAL_HOLDOUT_JSON="+JSON.stringify(result));return;
 }
 const result=evaluateStudy(rows);
 if(process.argv.includes("--check")){
   const expected=JSON.parse(await readFile(output,"utf8"));
   if(JSON.stringify(expected)!==JSON.stringify(result))throw Error("Committed output differs");
 }else{await mkdir(dirname(output),{recursive:true});await writeFile(output,JSON.stringify(result,null,2)+"\n");}
 console.log(JSON.stringify({split:result.split,coverage:result.coverage,calibration:result.calibration,scenarios:result.scenarios.map(s=>({charge:s.charge,waitCost:s.waitCost,baseline:s.baseline,paired:s.paired}))},null,2));
}
main().catch(e=>{console.error(e);process.exitCode=1;});
