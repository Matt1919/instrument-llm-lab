"use strict";
const $ = id => document.getElementById(id);
const url = new URL(location.href);
const params = url.searchParams;
let zh = params.get("lang") === "zh" || params.get("lang") === "zh-CN";
let quant = params.get("view") === "quant";
let archive, review, translations, paired, current, liveMode;
const txt = (en, cn) => zh ? cn : en;
const modes = {
  solo: ["Standard FP16", "普通 FP16"],
  v2: ["V2 · Fixed K=1", "V2 · 固定 K=1"],
  v4: ["V4 · Adaptive K", "V4 · 动态 K"],
  v5: ["V5 · NF4 draft", "V5 · 草稿 NF4"],
  v6: ["V6 · 16-layer draft", "V6 · 16 层草稿"],
  fixed: ["Fixed cache · No replay", "固定缓存 · 不回放"],
  v7: ["V7 · Draft + graphs", "V7 · 推测 + 图回放"],
  solo_graph: ["Standard + graphs", "普通解码 + 图回放"]
};
const original = {
  "fp16-solo":["FP16 · Standard","FP16 · 普通"],
  "fp16-draft":["FP16 · Draft K=4","FP16 · 推测 K=4"],
  "nf4-solo":["NF4 · Standard","NF4 · 普通"],
  "nf4-draft":["NF4 · Draft K=4","NF4 · 推测 K=4"]
};
const nameOf = key => txt(...(modes[key] || original[key]));
const fixed = value => value.toFixed(2);
const pct = n => (n > 0 ? "+" : "") + fixed(n) + "%";
const translated = c => zh ? c.question : translations.questions[c.id];
const allCases = () => archive.cases.concat(paired.extra);
const setText = (id,value) => { $(id).textContent = value; };
const setPressed = (id,value) => $(id).setAttribute("aria-pressed",String(value));
const select = (id,key) => {
  if (key && Array.from($(id).options).some(o=>o.value === key)) $(id).value = key;
};
const staticLabels = Array.from(document.querySelectorAll("[data-zh]"),node=>[node,node.textContent]);
let prefixData, kvStudy="arms", kvIndex=4;
function renderPrefix(){
  const {full,explicit,one,long}=prefixData.control;
  for(const [key,arm] of Object.entries({full,explicit,long})){
    setText("control-"+key,fixed(arm.median_ms)+" ms");
  }
  const reduction=(100*(1-long.median_ms/explicit.median_ms)).toFixed(1)+"%";
  setText("control-conclusion",txt(
    'With an explicit mask, caching one token took '+fixed(one.median_ms)+' ms. Reusing 1,692 tokens cut median latency by '+reduction+' versus full prefill with the same mask policy. The paired saving was '+fixed(long.vs_explicit_ms)+' ms.',
    '在显式掩码下，缓存 1 个 token 耗时 '+fixed(one.median_ms)+' ms。复用 1,692 个 token 后，相比同样使用显式掩码的完整预填充，延迟中位数降低 '+reduction+'，按题配对的节省时间中位数为 '+fixed(long.vs_explicit_ms)+' ms。'));
  const arms=prefixData[kvStudy];
  const result=arms[kvIndex];
  for (const [id,key] of [["kv-main","arms"],["kv-short","short"]]){
    setPressed(id,key===kvStudy);
    $(id).onclick=()=>{
      kvStudy=key;
      kvIndex=prefixData[key].length-1;
      renderPrefix();
    };
  }
  const bars=$("kv-bars");
  bars.replaceChildren();
  const maximum=Math.max(...arms.map(a=>a.median_ms));
  arms.forEach((a,i)=>{
    const row=document.createElement(i?"button":"div");
    row.className="kv-row";
    if(i){
      row.setAttribute("aria-pressed",String(i===kvIndex));
      row.onclick=()=>{
        kvIndex=i;
        renderPrefix();
        bars.children[i].focus({preventScroll:true});
      };
    }
    const label=document.createElement("span");
    label.textContent=i?a.prefix:txt("Full","无缓存");
    const bar=document.createElement("span");
    bar.style.width=(100*a.median_ms/maximum)+"%";
    const time=document.createElement("span");
    time.textContent=fixed(a.median_ms)+" ms";
    row.append(label,bar,time);
    bars.append(row);
  });
  setText("kv-name",result.prefix+txt(" CACHED TOKENS"," 个缓存 TOKEN"));
  setText("kv-value",txt("Saved ","节省 ")+fixed(result.saved_ms)+" ms");
  setText("kv-ci",txt("Paired median · 95% CI ","配对中位数 · 95% 置信区间 ")+result.ci95.map(fixed).join("–")+" ms");
  setText("kv-size",fixed(result.kv_mib)+" MiB");
  setText("kv-setup",fixed(result.setup_ms)+" ms");
  setText("kv-hits",result.break_even_hits??"—");
  const n=prefixData.pairs_per_arm, m=prefixData.followups;
  setText("kv-parity",(n-result.first_token_differences.length)+"/"+n+
    txt(" first tokens matched. "," 次首 token 一致。")+(m-result.sequence_differences.length)+"/"+m+
    txt(" follow-ups matched through 16 tokens or EOS."," 道补充题的输出一致，最长检查 16 个 token 或至结束符。"));
}
let servingData, workload="mixed";
function renderServing(){
  const data=servingData[workload];
  const metric=$("sched-metric").value;
  const paths=servingData.dispatch;
  const before=fixed(paths.implicit_native.median_ms), after=fixed(paths.implicit_expanded.median_ms);
  setText("dispatch-note",txt(
    "Profiler follow-up. The mask switch also changed how KV heads were represented. Keeping implicit masking and expanding the KV heads changed SDPA from math to efficient attention ("+before+" → "+after+" ms).",
    "Profiler 复核发现，切换掩码也改变了 KV 头的表示。保持隐式掩码，仅展开 KV 头，SDPA 就从 math 切到 efficient attention（"+before+" → "+after+" ms）。"));
  for(const key of ["mixed","uniform"]){
    setPressed(key+"-load",key===workload);
    $(key+"-load").onclick=()=>{workload=key;renderServing();};
  }
  $("sched-metric").onchange=renderServing;
  const bars=$("sched-bars");
  bars.replaceChildren();
  const max=Math.max(...Object.values(data).map(r=>r[metric]));
  for(const [key,label] of [["serial",txt("Serial","串行")],["waves",txt("Fixed waves","固定分批")],
      ["continuous",txt("Continuous","连续补位")],["paged",txt("With pages","补位 + 分页")]]){
    const row=document.createElement("div");
    row.className="sched-row";
    const name=document.createElement("span"),bar=document.createElement("span"),val=document.createElement("span");
    name.textContent=label;
    const x=data[key][metric];
    bar.style.width=(100*x/max)+"%";
    val.textContent=metric==="peak_slots"?String(x):fixed(x);
    row.append(name,bar,val);
    bars.append(row);
  }
  const change=(data.continuous[metric]/data.waves[metric]-1)*100;
  setText("sched-delta",(change>0?"+":"")+change.toFixed(1)+"%");
  const higher=metric==="tps";
  const tip=higher?txt("Higher is better. ","越高越好。"):txt("Lower is better. ","越低越好。");
  setText("sched-note",tip+(workload==="mixed"?
    txt("Caps of 32, 4, 8 and 16 tokens leave room for new requests before a wave ends.","上限依次为 32、4、8、16 个 token。短请求完成后就可以接纳新请求。"):
    txt("All requests used 12 tokens. Wave and continuous schedules were identical. The difference reflects run variability.","每题都生成了 12 个 token。两种调度的执行顺序相同，差值反映运行波动。")));
  for(const mode of ["full","tight","pages"]){
    setText("pool-"+mode,fixed(servingData.capacity[workload][mode].allocated_mib)+" MiB");
  }
}
let streamData;
function renderStream(){
  const group=streamData[$("stream-load").value];
  const metric=$("stream-metric").value,rank=$("stream-rank").value;
  const rate=metric==="tps";
  $("stream-rank").disabled=rate;
  $("stream-rank").parentElement.hidden=rate;
  for(const id of ["stream-load","stream-rank","stream-metric"]) $(id).onchange=renderStream;
  const values=Object.entries(group).map(([key,r])=>[key,rate?r.tps:r[metric][rank]]);
  const max=Math.max(...values.map(([,v])=>v),.0001);
  const labels={waves:txt("Fixed waves","固定分批"), whole:txt("Whole prefill","整段补位"),
    c64:txt("64 tokens","64 分块"), c128:txt("128 tokens","128 分块"),vllm:"vLLM"};
  const bars=$("stream-bars");
  bars.replaceChildren();
  for(const [key,value] of values){
    const row=document.createElement("div");
    row.className="sched-row stream-"+key;
    const name=document.createElement("span"),bar=document.createElement("span"),val=document.createElement("span");
    name.textContent=labels[key];
    bar.style.width=100*value/max+"%";
    val.textContent=value===null?"—":fixed(value);
    row.append(name,bar,val);
    bars.append(row);
  }
  setText("stream-caption",rate?txt("Tokens/s · Higher is better. Median of five trace rates including idle time.",
    "单位为 tokens/s，越高越好。取五条轨迹各自吞吐量的中位数，计入请求间的空闲时间。"):
    txt("Milliseconds · Lower is better. Percentiles pool observations across five traces.",
    "单位为毫秒，越低越好。合并五条轨迹的观测值后计算分位数。"));
  setText("stream-scope",group.vllm?txt("vLLM uses a community Windows build in eager mode with the same HTTP wrapper. Its internal scheduler and CUDA stack differ.",
    "vLLM 使用社区 Windows 版和 eager 模式，共用同一个 HTTP 接口。内部调度和 CUDA 软件栈不同。"):"");
}
function language() {
  if(prefixData) renderPrefix();
  if(servingData) renderServing();
  if(streamData) renderStream();
  document.documentElement.lang = zh ? "zh-CN" : "en";
  document.title = txt("Instrument LLM Lab · Inference on an RTX 5070","仪器手册推理实验 · Instrument LLM Lab");
  staticLabels.forEach(([node,en]) => {node.textContent = txt(en,node.dataset.zh);});
  setPressed("en",!zh);
  setPressed("zh",zh);
  $("guide").href = "https://github.com/Matt1919/instrument-llm-lab" + txt("#reproduce","/blob/main/README.zh-CN.md");
  if (liveMode) setText("live-help",txt("Local model ready. Edit the passage and question below. ","本地模型已就绪，可编辑下方资料和问题。") + nameOf(liveMode) + (["v7","solo_graph"].includes(liveMode)?txt(" · 512 cached positions"," · 最多 512 个缓存位置"):""));
}
function save() {
  for (const [k,v,def] of [
    ["lang",zh?"zh":"en","en"],["case",$("case").value,"R11"],["mode",$("mode").value,$("case").value==="R11"?"nf4-solo":""],
    ["load",$("run-select").value,"retest"],["set",$("set").value,"test"],
    ["scope",$("scope").value,"test"],["view",quant?"quant":"speed","speed"]]) {
    if (v===def) params.delete(k);
    else params.set(k,v);
  }
  url.hash = location.hash;
  history.replaceState(null,"",url);
}
function make(tag,text) {
  const n=document.createElement(tag);
  if (text!==undefined) n.textContent=text;
  return n;
}
function table(labels,rows,highlight,speedIndex) {
  const head=make("tr"),body=$("metrics-body");
  for (const label of labels) {
    const th=make("th",label);
    th.scope="col";
    head.append(th);
  }
  $("metrics-head").replaceChildren(head);
  body.replaceChildren();
  const max=Math.max(...rows.map(r=>Number(r[speedIndex])));
  for (const row of rows) {
    const tr=make("tr");
    if(row[0]===highlight) tr.className="selected";
    row.forEach((s,i)=>{
      const td=make("td",s);
      if(i===speedIndex) {
        td.className="tps";
        const meter=make("div"),track=make("i"),bar=make("span");
        meter.className="meter";
        bar.style.width=100*Number(s)/max+"%";
        track.append(bar);
        meter.append(track,make("b",s));
        td.replaceChildren(meter);
      }
      tr.append(td);
    });
    body.append(tr);
  }
}
function stats() {
  setPressed("speed-tab",!quant);
  setPressed("quant-tab",quant);
  $("speed-controls").hidden=quant;
  $("quant-controls").hidden=!quant;
  if(quant) {
    const group=archive.summary[$("scope").value];
    const f=group["fp16-solo"],q=group["nf4-solo"];
    table(txt(["Target & decoding","Passed","Median","Peak GPU","Tokens/s","Accepted"],
              ["主模型与解码","通过","耗时中位数","峰值显存","Token/s","接受率"]),
      Object.entries(group).map(([k,r])=>[nameOf(k),r.exact+"/"+r.n_cases,fixed(r.median_ms/1000)+" s",
        fixed(r.peak_MiB/1024)+" GiB",r.output_tokens_per_s.toFixed(1),r.draft_accept_pct===null?"—":r.draft_accept_pct+"%"]),
      nameOf("nf4-solo"),4);
    setText("change","−"+(100*(1-q.peak_MiB/f.peak_MiB)).toFixed(1)+"%");
    setText("reading",txt("Peak allocated memory with the NF4 target and standard decoding. Passed "+q.exact+"/"+q.n_cases+" questions, compared with "+f.exact+"/"+f.n_cases+" at FP16.",
      "普通解码下，主模型 NF4 量化后的峰值显存变化。NF4 通过 "+q.exact+"/"+q.n_cases+" 题，FP16 通过 "+f.exact+"/"+f.n_cases+" 题。"));
    setText("metrics-caption",txt("Separate experiment. Each configuration ran in its own process. Peak memory includes model weights and caches. Accuracy uses pass one, timing uses both passes.",
      "这是独立的早期量化实验。每个配置独立启动进程，峰值为 PyTorch 已分配显存，包含模型和缓存。评分取首轮，计时用两轮。"));
    return;
  }
  const data=paired.groups[$("run-select").value][$("set").value];
  const pair=data.pairs.v7_vs_solo_graph;
  table(txt(["Configuration","Tokens/s","P95","First write","Accepted","Passed"],
            ["运行配置","Token/s","P95","首次写入","接受率","通过"]),
    Object.keys(modes).map(k=>{
      const r=data.metrics[k];
      return [nameOf(k),fixed(r.tps),fixed(r.p95_ms/1000)+" s",Math.round(r.median_first_ms)+" ms",
        r.acceptance===null?"—":fixed(100*r.acceptance)+"%",r.exact/2+"/"+r.requests/2];
    }),nameOf("v7"),1);
  setText("change",pct(pair.gain_pct));
  const ci=pair.ci95_pct.map(pct).join(txt(" to "," 至 "));
  const wins=pair.faster_requests+"/"+data.metrics.v7.requests;
  setText("reading",txt("V7 vs. standard decoding with graph replay on both sides. V7 finished sooner on "+wins+" requests. Paired 95% interval from "+ci+".",
    "两边都开启图回放，V7 相对普通解码的吞吐变化。V7 在 "+wins+" 次请求中更快，配对 95% 区间为 "+ci+"。"));
  setText("metrics-caption",txt("One RTX 5070, FP16 target, two passes. The table reports questions passed per pass. Both passes produced the same answers. Scroll sideways on small screens.",
    "单张 RTX 5070，主模型为 FP16。表中通过数按单轮计，两轮输出一致。小屏可横向滚动。"));
}
function questions(id) {
  const menu=$("case");
  menu.replaceChildren();
  for(const [split,label] of [["test",txt("Original test","原测试题")],["fresh",txt("Additional","补充题")],["dev",txt("Development","开发题")]]) {
    const opt=make("optgroup"); opt.label=label;
    for(const c of allCases().filter(x=>x.split===split)) opt.append(new Option(c.id+" · "+translated(c),c.id));
    menu.append(opt);
  }
  menu.value="R11";
  select("case",id);
}
function choose(id,key,reset=true) {
  select("case",id);
  current=allCases().find(x=>x.id===$("case").value);
  const menu=$("mode");
  menu.replaceChildren();
  for(const [options,title] of [
    [paired.cases[current.id]?Object.keys(modes):[],txt("Speed study","速度实验")],
    [Object.keys(current.runs),txt("Target quantization","主模型量化实验")]]) {
    if (!options.length) continue;
    const group=make("optgroup"); group.label=title;
    for (const k of options) group.append(new Option(nameOf(k),k));
    menu.append(group);
  }
  select("mode",current.split==="dev"?"fp16-solo":"v7");
  select("mode",key);
  show(reset);
}
function show(resetInput=false) {
  const c=current,k=$("mode").value;
  const old=Object.hasOwn(original,k);
  const r=old?c.runs[k]:paired.cases[c.id];
  const data=old?null:r[$("run-select").value][k];
  $("case-batch").hidden=old;
  $("recording").value=$("run-select").value;
  setText("case-label",c.id+" · "+c.vendor);
  setText("question",translated(c));
  setText("original-text",c.question);
  $("original").hidden=zh;
  setText("evidence",c.evidence);
  setText("source-title",c.section+" · PDF p. "+c.page);
  $("source").href=c.source;
  setText("pass",r.exact?txt("Fields passed","字段通过"):txt("Check failed","未通过"));
  $("pass").className="status"+(r.exact?" pass":"");
  setText("answer",r.answer||txt("(empty output)","（无输出）"));
  let timing=old?txt("Median of two requests","两次请求中位数")+" "+fixed(r.latency_ms/1000)+" s · "+r.output_tokens+" tokens":
    txt("Pass 1 / 2","两轮耗时")+" "+data.ms.map(x=>Math.round(x)).join(" / ")+" ms · "+r.tokens+" tokens";
  if(data?.proposed) timing+=" · "+data.accepted+"/"+data.proposed+txt(" accepted"," 已接受");
  setText("timing",timing);
  const precision=k.startsWith("nf4-")?"nf4":"fp16";
  const entry=review.cases[c.id]?.[precision];
  $("note-review").hidden=!entry;
  if(entry) {
    setText("note-rating",txt("Prose review · ","说明复核 · ")+txt(translations.ratings[entry.rating],review.labels[entry.rating]));
    setText("note-reason",txt(translations.reviews[c.id][precision],entry.reason));
  }
  $("gold").replaceChildren();
  for(const [field,value] of Object.entries(c.gold)) {
    const ok=r.fields[field];
    const line=make("div",(ok?"✓ ":"✗ ")+field+" = "+JSON.stringify(value));
    if(!ok) line.className="miss";
    $("gold").append(line);
  }
  document.querySelectorAll("[data-example]").forEach(btn=>btn.setAttribute("aria-pressed",String(btn.dataset.example===c.id+":"+k)));
  if(resetInput) {
    $("custom-evidence").value=c.evidence;
    $("custom-question").value=translated(c);
    setText("live-answer","");
  }
}
function switchLanguage(value) {
  const untouched=$("custom-question").value===translated(current);
  const id=current.id,k=$("mode").value;
  zh=value;
  language();
  questions(id);
  choose(id,k,false);
  if(untouched) $("custom-question").value=translated(current);
  stats(); profile(); save();
}
function profile() {
  const p=paired.profile;
  const draft=fixed(p.draft_ms/1000),share=(p.draft_ms*100/p.total_ms).toFixed(1);
  const saved=fixed((p.solo_steps_ms-p.verify_ms)/1000);
  setText("profile-text",txt("On 12 development questions, checking four-token blocks saved "+saved+" seconds of target work. The draft took "+draft+" seconds ("+share+"% of total time). That led me to test shorter windows and then replay GPU work with CUDA Graphs.",
    "在 12 道开发题上，每轮最多猜 4 个 token 时，主模型校验节省 "+saved+" 秒，草稿却用了 "+draft+" 秒，占总时间的 "+share+"%。因此后续实验分别测试缩短窗口和使用 CUDA Graphs 回放。"));
}
async function copy(id,value) {
  const btn=$(id),old=btn.textContent;
  try {
    await navigator.clipboard.writeText(value);
    btn.textContent=txt("Copied","已复制");
    setTimeout(()=>{btn.textContent=old;},1400);
  } catch { window.prompt(txt("Copy this text","复制内容"),value); }
}
async function local() {
  if(!["127.0.0.1","localhost"].includes(location.hostname)) return;
  try {
    const reply=await fetch("api/status");
    if(!reply.ok) return;
    const data=await reply.json();
    if(!data.live) return;
    liveMode=data.mode;
    $("live").hidden=false;
    language();
  } catch { return; }
}
async function ask(event) {
  event.preventDefault();
  const id=current.id;
  $("ask").disabled=true;
  setText("live-answer",txt("Generating…","正在生成…"));
  try {
    const response=await fetch("api/ask",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({id,evidence:$("custom-evidence").value,question:$("custom-question").value,language:zh?"zh":"en"})});
    const result=await response.json();
    if(!response.ok) throw Error(result.error);
    if(current.id===id) setText("live-answer",result.answer+"\n\n"+fixed(result.latency_ms/1000)+" s · "+result.tokens+" tokens");
  } catch(e) {if(current.id===id) setText("live-answer",e.message);}
  finally {$("ask").disabled=false;}
}
async function main(){
  language();
  const files=["results/demo.json","results/note-review.json","data/english.json","results/paired.json","results/prefix.json","results/serving.json","results/online.json"];
  [archive,review,translations,paired,prefixData,servingData,streamData]=await Promise.all(files.map(async path=>{
    const response=await fetch(path);
    if(!response.ok) throw Error(path);
    return response.json();
  }));
  renderPrefix();
  renderServing();
  renderStream();
  select("run-select",params.get("load"));
  select("set",params.get("set"));
  select("scope",params.get("scope"));
  questions(params.get("case"));
  choose($("case").value,params.get("mode")||(params.has("case")?"fp16-solo":"nf4-solo"));
  stats();profile();
  $("en").onclick=()=>switchLanguage(false);
  $("zh").onclick=()=>switchLanguage(true);
  for(const id of ["speed-tab","quant-tab"]) $(id).onclick=()=>{
    quant=id==="quant-tab";stats();save();
  };
  for(const id of ["scope","set"]) $(id).onchange=()=>{stats();save();};
  for(const id of ["run-select","recording"]) $(id).onchange=()=>{
    $("run-select").value=$(id).value;stats();show();save();
  };
  $("case").onchange=()=>{choose($("case").value,$("mode").value);save();};
  $("mode").onchange=()=>{show();save();};
  document.querySelectorAll("[data-example]").forEach(btn=>btn.onclick=()=>{
    choose(...btn.dataset.example.split(":"));save();
  });
  $("share").onclick=()=>{save();const link=new URL(location.href);link.hash="cases";copy("share",link.href);};
  $("copy").onclick=()=>copy("copy",$("commands").textContent);
  $("live").onsubmit=ask;
  if(location.hash || params.has("case")) {
    const dest=$(location.hash.slice(1)||(params.has("case")?"cases":""));
    if(dest) dest.scrollIntoView({behavior:"instant"});
  }
  await local();
}
main().catch(e=>{
  $("error").hidden=false;
  setText("error",txt("The saved runs could not be loaded. Reload the page or run python serve.py locally. ","无法载入测量结果，请刷新页面或在本地运行 python serve.py。")+e.message);
});
