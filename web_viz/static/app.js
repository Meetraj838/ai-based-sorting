"use strict";
const C={cyan:"#00e5ff",purple:"#7c4dff",magenta:"#e040fb",green:"#00e676",amber:"#ffab00",red:"#ff1744",bg:"#0b0b14",t1:"#e2e2ea",t2:"#7a7a92",t3:"#3e3e54",grid:"rgba(255,255,255,0.04)"};
let T=null,curPhase=-1,PD=[];
const A={f:0,total:0,playing:false,timer:null,done:false};

document.addEventListener("DOMContentLoaded",async()=>{
  T=await(await fetch("/api/trace")).json();
  document.getElementById("subtitle").textContent=`n=${T.config.n}  dist=${T.config.distribution}  seed=${T.config.seed}`;
  initCv();prepPhases();
  document.getElementById("btnNext").onclick=nextAct;
  document.getElementById("btnPrev").onclick=()=>go(Math.max(curPhase-1,0));
  document.getElementById("btnReset").onclick=()=>{stop();go(0);};
  document.getElementById("btnPlay").onclick=togglePlay;
  go(0);
});
function initCv(){document.querySelectorAll("canvas").forEach(cv=>{const d=2;cv.width=cv.clientWidth*d;cv.height=cv.clientHeight*d;cv.getContext("2d").scale(d,d)});}
function prepPhases(){
  const se=T.events.find(e=>e.type==="sample_selected");
  const ts=T.events.filter(e=>e.type==="model_training_step");
  const tr=T.events.find(e=>e.type==="model_trained");
  const as=T.events.filter(e=>e.type==="element_assigned");
  const en=T.events.filter(e=>e.type==="recursion_enter");
  const ex=T.events.filter(e=>e.type==="recursion_exit");
  const is=T.events.filter(e=>e.type==="insertion_sort_step");
  const ms=T.events.filter(e=>e.type==="overflow_merge_step");
  const er=T.events.find(e=>e.type==="prediction_errors");
  const b=sz=>Math.max(1,Math.ceil(sz/70));
  PD=[
    {total:35},
    {total:se?se.payload.indices.length:1,indices:se?.payload.indices||[],values:se?.payload.values||[]},
    {total:ts.length||1,events:ts,trained:tr},
    {total:Math.ceil(as.length/b(as.length))||1,events:as,batch:b(as.length),errEv:er},
    {total:(en.length+ex.length)||1,enters:en,exitIds:new Set(ex.map(e=>e.payload.node_id))},
    {total:30,events:is},
    {total:ms.length?ms.length:1,events:ms},
    {total:40}
  ];
}
function go(idx){if(idx<0||idx>7)return;stop();curPhase=idx;A.f=0;A.total=PD[idx].total;A.done=false;
  document.querySelectorAll(".tl-node").forEach((n,i)=>{n.classList.toggle("active",i===idx);n.classList.toggle("completed",i<idx);});
  document.querySelectorAll(".tl-connector").forEach((c,i)=>{c.classList.toggle("completed",i<idx);});
  document.querySelectorAll(".phase-card").forEach((c,i)=>{c.classList.toggle("active",i===idx);c.classList.toggle("completed",i<idx);});
  render();document.getElementById("phase-"+idx)?.scrollIntoView({behavior:"smooth",block:"center"});
}
function nextAct(){if(!A.done){A.f=A.total-1;A.done=true;stop();render();}else go(Math.min(curPhase+1,7));}
function togglePlay(){A.playing?stop():start();}
function start(){A.playing=true;updIcon();tick();}
function stop(){A.playing=false;clearTimeout(A.timer);updIcon();}
function tick(){if(!A.playing)return;if(A.f<A.total-1){A.f++;render();if(A.f>=A.total-1){A.done=true;A.timer=setTimeout(()=>{if(A.playing&&curPhase<7){go(curPhase+1);start();}else stop();},700);return;}}
  const s=11-parseInt(document.getElementById("speedSlider").value);A.timer=setTimeout(tick,s*22);}
function updIcon(){document.getElementById("iconPlay").style.display=A.playing?"none":"block";document.getElementById("iconPause").style.display=A.playing?"block":"none";}
function render(){[rInput,rSample,rTrain,rAssign,rRecurse,rInsert,rMerge,rDone][curPhase](A.f);}

// ── Helpers ──
function gc(id){const cv=document.getElementById(id);return{ctx:cv.getContext("2d"),w:cv.clientWidth,h:cv.clientHeight};}
function clr(ctx,w,h){ctx.clearRect(0,0,w,h);}
function lerp(a,b,t){const p=(s,i)=>parseInt(s.slice(1+i*2,3+i*2),16);return`rgb(${Math.round(p(a,0)*(1-t)+p(b,0)*t)},${Math.round(p(a,1)*(1-t)+p(b,1)*t)},${Math.round(p(a,2)*(1-t)+p(b,2)*t)})`;}
function grad(ctx,cols,x0,y0,x1,y1){const g=ctx.createLinearGradient(x0,y0,x1,y1);cols.forEach((c,i)=>g.addColorStop(i/(cols.length-1),c));return g;}
function setSt(id,h){document.getElementById(id).innerHTML=h;}
function stH(pairs){return pairs.map(([l,v,c])=>`<span class="stat"><span class="stat-label">${l}</span><span class="stat-value ${c||''}">${v}</span></span>`).join("");}
function rr(ctx,x,y,w,h,r){ctx.moveTo(x+r,y);ctx.arcTo(x+w,y,x+w,y+h,r);ctx.arcTo(x+w,y+h,x,y+h,r);ctx.arcTo(x,y+h,x,y,r);ctx.arcTo(x,y,x+w,y,r);ctx.closePath();}
function dash(ctx,x0,y0,x1,y1,col,lw,d){ctx.save();ctx.strokeStyle=col;ctx.lineWidth=lw;ctx.setLineDash(d);ctx.globalAlpha=0.7;ctx.beginPath();ctx.moveTo(x0,y0);ctx.lineTo(x1,y1);ctx.stroke();ctx.restore();}
function ease(t){return t<0.5?4*t*t*t:1-Math.pow(-2*t+2,3)/2;}

function drawBars(ctx,w,h,vals,opts={}){
  const{colors,gap=1,pad={t:20,b:30,l:40,r:16},yMax:ym,label,alphaFn}=opts;
  const n=vals.length,pw=w-pad.l-pad.r,ph=h-pad.t-pad.b,bw=Math.max(1,(pw-gap*(n-1))/n),yM=ym||Math.max(...vals,1);
  ctx.strokeStyle=C.grid;ctx.lineWidth=0.5;
  for(let i=0;i<=4;i++){const y=pad.t+ph*(1-i/4);ctx.beginPath();ctx.moveTo(pad.l,y);ctx.lineTo(w-pad.r,y);ctx.stroke();ctx.fillStyle=C.t3;ctx.font="9px 'JetBrains Mono'";ctx.textAlign="right";ctx.fillText((yM*i/4).toFixed(0),pad.l-6,y+3);}
  for(let i=0;i<n;i++){const x=pad.l+i*(bw+gap),bh=(vals[i]/yM)*ph,y=pad.t+ph-bh;
    if(typeof colors==="function")ctx.fillStyle=colors(i,n);else ctx.fillStyle=colors||C.cyan;
    ctx.globalAlpha=alphaFn?alphaFn(i,n):0.85;
    ctx.fillRect(x,y,Math.max(1,bw),bh);}
  ctx.globalAlpha=1;
  if(label){ctx.fillStyle=C.t3;ctx.font="10px 'JetBrains Mono'";ctx.textAlign="center";ctx.fillText(label,w/2,h-4);}
}

// ── Phase 0: Input (bars grow) ──
function rInput(f){
  const{ctx,w,h}=gc("cv-input");clr(ctx,w,h);
  const data=T.input_data,prog=ease((f+1)/PD[0].total);
  const scaled=data.map(v=>v*prog);
  drawBars(ctx,w,h,scaled,{colors:(i,n)=>lerp(C.purple,C.cyan,i/n),yMax:Math.max(...data),label:"Element index →",
    alphaFn:(i,n)=>{const reveal=prog*n*1.3;return i<reveal?0.85:0;}});
  const mn=Math.min(...data),mx=Math.max(...data),avg=data.reduce((a,b)=>a+b,0)/data.length;
  setSt("stats-0",stH([["n",data.length,"accent"],["min",mn.toFixed(1)],["max",mx.toFixed(1)],["mean",avg.toFixed(1)]]));
  document.getElementById("desc-0").textContent=`${data.length} elements from a ${T.config.distribution} distribution`;
}

// ── Phase 1: Sampling (highlight one by one) ──
function rSample(f){
  const{ctx,w,h}=gc("cv-sampling");clr(ctx,w,h);
  const data=T.input_data,pd=PD[1],shown=Math.min(f+1,pd.indices.length);
  const highlighted=new Set(pd.indices.slice(0,shown));
  const n=data.length,pad={t:20,b:30,l:40,r:16},pw=w-pad.l-pad.r,ph=h-pad.t-pad.b,bw=Math.max(1,pw/n),yM=Math.max(...data);
  ctx.strokeStyle=C.grid;ctx.lineWidth=0.5;
  for(let i=0;i<=4;i++){const y=pad.t+ph*(1-i/4);ctx.beginPath();ctx.moveTo(pad.l,y);ctx.lineTo(w-pad.r,y);ctx.stroke();}
  for(let i=0;i<n;i++){const x=pad.l+i*bw,bh=(data[i]/yM)*ph,y=pad.t+ph-bh,hl=highlighted.has(i);
    ctx.fillStyle=hl?C.cyan:C.t3;ctx.globalAlpha=hl?1:0.18;ctx.fillRect(x,y,Math.max(1,bw-0.5),bh);
    if(hl){ctx.fillStyle=C.cyan;ctx.globalAlpha=0.3;ctx.fillRect(x,y-4,Math.max(1,bw-0.5),bh+4);}
  }
  ctx.globalAlpha=1;ctx.fillStyle=C.t3;ctx.font="10px 'JetBrains Mono'";ctx.textAlign="center";
  ctx.fillText(`Sampled ${shown} of ${pd.indices.length} elements`,w/2,h-4);
  setSt("stats-1",stH([["sampled",`${shown}/${pd.indices.length}`,"accent"],["rate",(T.config.sample_rate*100).toFixed(0)+"%"],["n",T.config.n]]));
}

// ── Phase 2: CDF Training (scatter + regression animate) ──
function rTrain(f){
  const{ctx,w,h}=gc("cv-cdf");clr(ctx,w,h);
  const pd=PD[2],stepIdx=Math.min(f,pd.events.length-1);
  if(!pd.events.length)return;
  const ev=pd.events[stepIdx].payload;
  const{fitted_x:fx,fitted_y:fy,slope:sl,intercept:ic,r2}=ev;
  const pad={t:24,b:36,l:50,r:20},pw=w-pad.l-pad.r,ph=h-pad.t-pad.b;
  const xMn=Math.min(...fx),xMx=Math.max(...fx),xR=xMx-xMn||1;
  // Grid
  ctx.strokeStyle=C.grid;ctx.lineWidth=0.5;
  for(let i=0;i<=5;i++){const y=pad.t+ph*(1-i/5);ctx.beginPath();ctx.moveTo(pad.l,y);ctx.lineTo(w-pad.r,y);ctx.stroke();
    ctx.fillStyle=C.t3;ctx.font="9px 'JetBrains Mono'";ctx.textAlign="right";ctx.fillText((i/5).toFixed(1),pad.l-6,y+3);}
  ctx.save();ctx.translate(12,pad.t+ph/2);ctx.rotate(-Math.PI/2);ctx.fillStyle=C.t2;ctx.font="10px 'JetBrains Mono'";ctx.textAlign="center";ctx.fillText("CDF",0,0);ctx.restore();
  // Scatter with trail effect
  for(let s=0;s<=stepIdx;s++){
    const se=pd.events[s].payload;const age=(stepIdx-s)/Math.max(1,stepIdx);
    for(let i=0;i<se.fitted_x.length;i++){
      const sx=pad.l+((se.fitted_x[i]-xMn)/xR)*pw,sy=pad.t+ph*(1-se.fitted_y[i]);
      ctx.beginPath();ctx.arc(sx,sy,s===stepIdx?3.5:2,0,Math.PI*2);
      ctx.fillStyle=s===stepIdx?C.cyan:C.purple;ctx.globalAlpha=s===stepIdx?0.9:0.15+age*0.1;ctx.fill();
    }
  }
  ctx.globalAlpha=1;
  // Regression line
  const ly0=sl*xMn+ic,ly1=sl*xMx+ic;
  const sx0=pad.l,sy0=pad.t+ph*(1-Math.max(0,Math.min(1,ly0)));
  const sx1=pad.l+pw,sy1=pad.t+ph*(1-Math.max(0,Math.min(1,ly1)));
  ctx.strokeStyle=C.magenta;ctx.lineWidth=2.5;ctx.globalAlpha=0.9;
  ctx.beginPath();ctx.moveTo(sx0,sy0);ctx.lineTo(sx1,sy1);ctx.stroke();
  // Glow
  ctx.strokeStyle=C.magenta;ctx.lineWidth=6;ctx.globalAlpha=0.15;
  ctx.beginPath();ctx.moveTo(sx0,sy0);ctx.lineTo(sx1,sy1);ctx.stroke();
  ctx.globalAlpha=1;
  ctx.fillStyle=C.t3;ctx.font="10px 'JetBrains Mono'";ctx.textAlign="center";ctx.fillText("Value →",w/2,h-6);
  const done=f>=pd.events.length-1&&pd.trained;
  setSt("stats-2",stH([["step",`${stepIdx+1}/${pd.events.length}`,"accent"],["slope",sl.toFixed(5)],["intercept",ic.toFixed(5)],["R²",r2.toFixed(4),"green"],["status",done?"TRAINED ✓":"learning…",done?"green":"amber"]]));
}

// ── Phase 3: Bucket Assignment (fill animation) ──
function rAssign(f){
  const b=gc("cv-buckets");clr(b.ctx,b.w,b.h);
  const a=gc("cv-array-assign");clr(a.ctx,a.w,a.h);
  const pd=PD[3],nb=T.config.num_buckets,cap=T.config.capacity;
  const evCount=Math.min((f+1)*pd.batch,pd.events.length);
  const counts=new Array(nb).fill(0);let ovf=0;
  const data=T.input_data,bCols=new Array(data.length).fill(C.t3),used=new Array(data.length).fill(false);
  for(let i=0;i<evCount;i++){
    const ev=pd.events[i].payload;
    if(ev.overflow)ovf++;else counts[ev.actual_bucket]++;
    const val=ev.value;for(let j=0;j<data.length;j++){
      if(!used[j]&&Math.abs(data[j]-val)<1e-9){used[j]=true;
        const bk=ev.overflow?ev.predicted_bucket:ev.actual_bucket;
        bCols[j]=lerp(C.cyan,C.magenta,bk/nb);break;}
    }
  }
  // Bucket bars
  const pad={t:20,b:30,l:36,r:16},pw=b.w-pad.l-pad.r,ph=b.h-pad.t-pad.b;
  const bw=Math.max(2,(pw-nb)/nb),yM=Math.max(...counts,cap,ovf,1);
  const capY=pad.t+ph*(1-cap/yM);
  dash(b.ctx,pad.l,capY,b.w-pad.r,capY,C.amber,1,[4,3]);
  b.ctx.fillStyle=C.amber;b.ctx.font="8px 'JetBrains Mono'";b.ctx.textAlign="left";b.ctx.fillText("cap="+cap,b.w-pad.r-40,capY-4);
  for(let i=0;i<nb;i++){const x=pad.l+i*(bw+1),bh=(counts[i]/yM)*ph,y=pad.t+ph-bh;
    b.ctx.fillStyle=lerp(C.cyan,C.magenta,i/nb);b.ctx.globalAlpha=0.85;b.ctx.fillRect(x,y,bw,bh);}
  b.ctx.globalAlpha=1;b.ctx.fillStyle=C.t3;b.ctx.font="10px 'JetBrains Mono'";b.ctx.textAlign="center";
  b.ctx.fillText(`${evCount} of ${pd.events.length} assigned`,b.w/2,b.h-4);
  // Array colored
  drawBars(a.ctx,a.w,a.h,data,{colors:i=>bCols[i],label:"Colored by bucket"});
  const rate=pd.errEv?(pd.errEv.payload.overflow_rate*100).toFixed(1)+"%":"—";
  setSt("stats-3",stH([["buckets",nb,"accent"],["capacity",cap],["assigned",evCount],["overflow",ovf,ovf>0?"amber":""],["ovf rate",rate]]));
}

// ── Phase 4: Recursion Tree (nodes appear) ──
function rRecurse(f){
  const{ctx,w,h}=gc("cv-recursion");clr(ctx,w,h);
  const pd=PD[4];if(!pd.enters.length){ctx.fillStyle=C.t2;ctx.font="13px Inter";ctx.textAlign="center";ctx.fillText("No recursion",w/2,h/2);setSt("stats-4","");return;}
  const showEnters=Math.min(f+1,pd.enters.length);
  const nodes={},children={};
  for(let i=0;i<showEnters;i++){const p=pd.enters[i].payload;
    nodes[p.node_id]={depth:p.depth,n:p.n,done:pd.exitIds.has(p.node_id)&&i<f,parent:p.parent_id};
    if(p.parent_id!==null)(children[p.parent_id]=children[p.parent_id]||[]).push(p.node_id);}
  const dg={};Object.entries(nodes).forEach(([id,info])=>(dg[info.depth]=dg[info.depth]||[]).push(parseInt(id)));
  const mD=Math.max(...Object.keys(dg).map(Number),0),pos={},nW=64,nH=28,pT=20;
  Object.entries(dg).forEach(([d,ids])=>{const dn=parseInt(d),tw=ids.length*nW+(ids.length-1)*12,sx=(w-tw)/2,y=pT+dn*(nH+24);
    ids.forEach((id,i)=>{pos[id]={x:sx+i*(nW+12)+nW/2,y:y+nH/2};});});
  // Edges
  ctx.strokeStyle=C.t3;ctx.lineWidth=1;ctx.globalAlpha=0.4;
  Object.entries(children).forEach(([pid,cids])=>{const pp=pos[parseInt(pid)];if(!pp)return;
    cids.forEach(cid=>{const cp=pos[cid];if(!cp)return;ctx.beginPath();ctx.moveTo(pp.x,pp.y+nH/2);ctx.lineTo(cp.x,cp.y-nH/2);ctx.stroke();});});
  ctx.globalAlpha=1;
  // Nodes
  const lastId=showEnters>0?pd.enters[showEnters-1].payload.node_id:-1;
  Object.entries(nodes).forEach(([id,info])=>{const p=pos[parseInt(id)];if(!p)return;
    const isNew=parseInt(id)===lastId,col=info.done?C.green:isNew?C.cyan:C.amber;
    ctx.fillStyle=col;ctx.globalAlpha=isNew?0.25:0.12;ctx.beginPath();rr(ctx,p.x-nW/2,p.y-nH/2,nW,nH,6);ctx.fill();
    ctx.globalAlpha=1;ctx.strokeStyle=col;ctx.lineWidth=isNew?2:1;ctx.beginPath();rr(ctx,p.x-nW/2,p.y-nH/2,nW,nH,6);ctx.stroke();
    ctx.fillStyle=col;ctx.font=`${isNew?"bold ":""}9px 'JetBrains Mono'`;ctx.textAlign="center";ctx.textBaseline="middle";
    ctx.fillText(`d${info.depth} n=${info.n}`,p.x,p.y);});
  setSt("stats-4",stH([["nodes",showEnters,"accent"],["max depth",mD],["completed",[...Object.values(nodes)].filter(n=>n.done).length,"green"]]));
}

// ── Phase 5: Insertion Sort (animate corrections) ──
function rInsert(f){
  const{ctx,w,h}=gc("cv-insertion");clr(ctx,w,h);
  const pd=PD[5],prog=ease((f+1)/PD[5].total);
  // Get global insertion sort events (full array size)
  const globalSteps=pd.events.filter(e=>e.payload.array_state.length>=T.config.n*0.8);
  if(globalSteps.length>1){
    const idx=Math.min(Math.floor(prog*globalSteps.length),globalSteps.length-1);
    const arr=globalSteps[idx].payload.array_state;
    const active=new Set(globalSteps[idx].payload.indices);
    drawBars(ctx,w,h,arr,{colors:(i,n)=>active.has(i)?C.amber:lerp(C.cyan,C.green,i/n),
      alphaFn:(i)=>active.has(i)?1:0.8,label:`Correction step ${idx+1} of ${globalSteps.length}`});
  } else {
    // Animate sorted array building up
    const arr=T.sorted_data,reveal=Math.floor(prog*arr.length);
    const partial=arr.map((v,i)=>i<=reveal?v:0);
    drawBars(ctx,w,h,partial,{colors:(i,n)=>i<=reveal?lerp(C.cyan,C.green,i/n):C.t3,yMax:Math.max(...arr),
      label:"After insertion sort correction pass"});
  }
  setSt("stats-5",stH([["comparisons",T.metrics.comparisons.toLocaleString(),"accent"],["corrections",pd.events.length],["progress",(prog*100).toFixed(0)+"%"],["status",f>=PD[5].total-1?"DONE ✓":"correcting…",f>=PD[5].total-1?"green":"amber"]]));
}

// ── Phase 6: Overflow Merge ──
function rMerge(f){
  const{ctx,w,h}=gc("cv-merge");clr(ctx,w,h);
  const pd=PD[6];
  if(!pd.events.length){ctx.fillStyle=C.t2;ctx.font="13px Inter";ctx.textAlign="center";ctx.fillText("No overflow — merge skipped",w/2,h/2);setSt("stats-6",stH([["overflow","0","green"]]));return;}
  const idx=Math.min(f,pd.events.length-1),ev=pd.events[idx].payload;
  const merged=ev.merged_so_far,rem=ev.remaining_overflow,total=merged+rem;
  const pad={t:60,b:60,l:60,r:60},pw=w-pad.l-pad.r,barH=32,y=h/2-barH/2;
  ctx.fillStyle=C.t3;ctx.globalAlpha=0.2;ctx.beginPath();rr(ctx,pad.l,y,pw,barH,6);ctx.fill();ctx.globalAlpha=1;
  const pct=merged/total,fw=pw*pct;
  ctx.fillStyle=grad(ctx,[C.cyan,C.magenta],pad.l,0,pad.l+pw,0);
  ctx.beginPath();rr(ctx,pad.l,y,fw,barH,6);ctx.fill();
  // Glow
  ctx.fillStyle=grad(ctx,[C.cyan,C.magenta],pad.l,0,pad.l+pw,0);ctx.globalAlpha=0.15;
  ctx.beginPath();rr(ctx,pad.l,y-4,fw,barH+8,10);ctx.fill();ctx.globalAlpha=1;
  ctx.fillStyle=C.t1;ctx.font="12px 'JetBrains Mono'";ctx.textAlign="center";ctx.fillText(`${(pct*100).toFixed(0)}% merged`,w/2,y+barH/2+4);
  ctx.fillStyle=C.t2;ctx.font="10px 'JetBrains Mono'";ctx.fillText(`${merged} of ${total} elements`,w/2,y+barH+24);
  setSt("stats-6",stH([["merged",merged,"accent"],["remaining",rem],["overflow",T.metrics.overflow_total,"amber"]]));
}

// ── Phase 7: Done (cascade reveal) ──
function rDone(f){
  const{ctx,w,h}=gc("cv-result");clr(ctx,w,h);
  const data=T.sorted_data,prog=ease((f+1)/PD[7].total),n=data.length;
  const reveal=Math.floor(prog*n*1.2);
  function rainbowCol(i,n){const t=i/n;
    if(t<0.25)return lerp("#00e5ff","#7c4dff",t*4);if(t<0.5)return lerp("#7c4dff","#e040fb",(t-0.25)*4);
    if(t<0.75)return lerp("#e040fb","#ff6d00",(t-0.5)*4);return lerp("#ff6d00","#00e676",(t-0.75)*4);}
  drawBars(ctx,w,h,data,{colors:(i,n)=>i<reveal?rainbowCol(i,n):C.t3,
    alphaFn:(i)=>i<reveal?0.9:0,label:f>=PD[7].total-1?"Sorted array — ascending order ✓":"Revealing sorted result…"});
  if(f>=PD[7].total-1){
    const st=T.correct?"PASS ✓":"FAIL ✗";
    setSt("stats-7",stH([["result",st,T.correct?"green":""],["n",T.config.n,"accent"],["comparisons",T.metrics.comparisons.toLocaleString()],["overflow",T.metrics.overflow_total],["distribution",T.config.distribution]]));
    document.getElementById("desc-7").textContent=`${T.config.n} elements sorted correctly with ${T.metrics.comparisons.toLocaleString()} comparisons`;
  } else {setSt("stats-7","");}
}
