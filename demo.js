const el = id => document.getElementById(id);
const names = {"fp16-solo":"FP16 · 普通","fp16-draft":"FP16 · 推测","nf4-solo":"4-bit NF4 · 普通","nf4-draft":"4-bit NF4 · 推测"};
let dataset;
let noteReview;
function option(select,value,label) {
  const o = document.createElement("option"); o.value=value; o.textContent=label; select.append(o);
}
function stats() {
  const body=el("metrics-body"); body.replaceChildren();
  for (const [mode,r] of Object.entries(dataset.summary[el("scope").value])) {
    const tr=document.createElement("tr");
    for (const x of [names[mode],r.exact+"/"+r.n_cases,(r.median_ms/1000).toFixed(2)+" s",(r.peak_MiB/1024).toFixed(2)+" GiB",r.output_tokens_per_s,r.draft_accept_pct===null?"—":r.draft_accept_pct+"%"]) {
      const td=document.createElement("td"); td.textContent=x; tr.append(td);
    }
    body.append(tr);
  }
}
function show(resetInput=true) {
  const c=dataset.cases.find(c=>c.id===el("case").value);
  const r=c.runs[el("mode").value];
  el("question").textContent=c.question; el("case-label").textContent=c.id+" · "+(c.split==="test"?"冻结测试":"开发集");
  el("source-title").textContent=c.vendor+" / "+c.section+" / PDF p."+c.page;
  el("evidence").textContent=c.evidence; el("source").href=c.source;
  el("answer").textContent=r.answer || "（无文本输出）"; el("pass").textContent=r.exact?"结构评分通过":"结构评分未通过"; el("pass").className=r.exact?"status pass":"status";
  el("timing").textContent=(r.latency_ms/1000).toFixed(2)+" s（"+r.repeats+" 次运行中位数） · 首轮输出 "+r.output_tokens+" 个 token";
  el("gold").textContent=JSON.stringify(c.gold,null,2)+"\n\n"+Object.entries(r.fields).map(([k,v])=>(v?"✓ ":"× ")+k).join("\n");
  const precision = el("mode").value.split("-")[0];
  const review = noteReview.cases[c.id]?.[precision];
  const panel = el("note-review");
  panel.hidden = !review;
  if (review) {
    el("note-rating").textContent = "修订说明 · " + noteReview.labels[review.rating];
    el("note-reason").textContent = review.reason;
  }
  if(resetInput){el("custom-evidence").value=c.evidence;el("custom-question").value=c.question;el("live-answer").textContent="";}
}
async function main(){
  const responses=await Promise.all([fetch("results/demo.json"),fetch("results/note-review.json")]);
  if(responses.some(response=>!response.ok))throw Error("无法读取实验结果或文字复核");
  [dataset,noteReview]=await Promise.all(responses.map(response=>response.json()));
  const cases=el("case");
  for(const c of dataset.cases)option(cases,c.id,c.id+" · "+c.question);
  for(const [key,title] of Object.entries(names))option(el("mode"),key,title);
  const query = new URLSearchParams(location.search);
  cases.value = dataset.cases.some(c => c.id === query.get("case")) ? query.get("case") : "R06";
  if (Object.hasOwn(names, query.get("mode"))) el("mode").value = query.get("mode");
  el("scope").onchange=stats;cases.onchange=()=>show();el("mode").onchange=()=>show(false);stats();show();
  if(["localhost","127.0.0.1"].includes(location.hostname)){
    try {
      const response=await fetch("api/status");
      if(response.ok){
        const status=await response.json();
        if(status.live){
          el("live").hidden=false;
          el("live-help").textContent="本机运行配置："+names[status.mode]+"。可以直接修改证据和问题。";
        }
      }
    } catch {}
  }
}
el("ask").onclick=async()=>{
  const btn=el("ask");btn.disabled=true;el("live-answer").textContent="正在生成…";
  try{const response=await fetch("api/ask",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({id:el("case").value,evidence:el("custom-evidence").value,question:el("custom-question").value})});
    const result=await response.json(); if(!response.ok)throw Error(result.error);el("live-answer").textContent=result.answer+"\n\n"+(result.latency_ms/1000).toFixed(2)+" s · "+result.tokens+" tokens";
  }catch(e){el("live-answer").textContent=e.message;}finally{btn.disabled=false;}
};
main().catch(e=>el("error").textContent=e.message);
