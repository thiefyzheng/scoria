#!/usr/bin/env python3
"""Minimal browser chat for a running scoria server (tools/serve.py).

usage: chat_ui.py [--port 8092] [--host 127.0.0.1] [--backend http://127.0.0.1:8090]
Serves one page at / and passes /v1/* through to the backend (same origin, so no CORS), streaming as it arrives.
The page renders streamed `reasoning_content` (collapsible), `content`, and `tool_calls` deltas (merged by index,
arguments concatenated as OpenAI streams them). Importing this module has no side effects (tests rely on it).
"""
import argparse, http.client, json, os, posixpath, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
_LOGO_SVG = None


def logo_svg():
    """Lazily read the official Scoria SVG logo (zero import-time I/O)."""
    global _LOGO_SVG
    if _LOGO_SVG is None:
        for rel in (("docs", "logo.svg"), ("site", "favicon.svg")):
            p = os.path.join(ROOT, *rel)
            if os.path.isfile(p):
                with open(p, "rb") as f:
                    _LOGO_SVG = f.read()
                break
        if _LOGO_SVG is None:
            _LOGO_SVG = b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16"></svg>'
    return _LOGO_SVG


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>scoria · chat</title>
<link rel="icon" type="image/svg+xml" href="/favicon.svg">
<style>
:root{color-scheme:dark;--bg:#0e1013;--card:#14171c;--rule:#252a33;--bd:#252a33;--txt:#d8dde4;--muted:#858e9b;
--red:#e03e2d;--green:#63c78a;--amber:#f59e0b;
--mono:'JetBrains Mono','Adwaita Mono','IBM Plex Mono',ui-monospace,SFMono-Regular,Menlo,monospace;
--sans:'IBM Plex Sans',system-ui,-apple-system,Segoe UI,sans-serif}
*{box-sizing:border-box}
html{background:var(--bg);color:var(--txt)}
body{margin:0;font:15px/1.6 var(--sans);-webkit-font-smoothing:antialiased;background:var(--bg);color:var(--txt);display:flex;flex-direction:column;height:100vh}
header{display:flex;gap:12px;align-items:center;padding:12px 18px;border-bottom:1px solid var(--bd);background:var(--card);flex-wrap:wrap;min-height:54px}
.brand{display:inline-flex;align-items:center;gap:8px;font:700 17px/1 var(--mono);letter-spacing:.02em;color:#f3f6fa}
.brand img{display:block}
.nav{display:inline-flex;gap:0;font:12.5px/1 var(--mono);margin-right:auto}
.nav a{color:var(--muted);text-decoration:none;padding:5px 10px;border:1px solid var(--bd);background:var(--bg)}
.nav a+a{border-left:none}
.nav a:hover{color:var(--txt);border-color:#485161}
.nav a.on{color:#fff;border-color:var(--red);background:#1b1314}
label{color:var(--muted);font:12.5px/1 var(--mono);display:inline-flex;align-items:center;gap:6px}
select,input{font:12.5px/1.2 var(--mono);background:var(--bg);color:var(--txt);border:1px solid var(--bd);padding:5px 8px}
select:focus,input:focus,textarea:focus{outline:none;border-color:var(--red)}
input[type=number]{width:72px}
button{font:12.5px/1.2 var(--mono);border:1px solid var(--bd);background:var(--bg);color:var(--txt);padding:6px 12px;cursor:pointer}
button:hover{border-color:#485161;color:#fff}
button.primary{background:var(--red);border-color:var(--red);color:#fff;font-weight:600}
button.primary:hover{background:#c93525;border-color:#c93525}
#log{flex:1;overflow-y:auto;padding:22px 18px}
.msg{max-width:860px;margin:0 auto 18px;word-wrap:break-word}
.user{background:var(--card);border:1px solid var(--bd);border-left:2px solid var(--red);padding:10px 14px;white-space:pre-wrap}
.md{line-height:1.65}
.md p{margin:0 0 10px}.md p:last-child{margin-bottom:0}
.md h1,.md h2,.md h3,.md h4{margin:14px 0 6px;color:#f3f6fa;line-height:1.3}
.md h1{font-size:19px}.md h2{font-size:16.5px}.md h3{font-size:15px}
.md ul,.md ol{margin:4px 0 10px;padding-left:22px}.md li{margin:2px 0}
.md blockquote{margin:8px 0;padding:4px 12px;border-left:2px solid var(--red);color:var(--muted)}
.md pre{background:#090b0e;border:1px solid var(--bd);padding:10px 12px;overflow-x:auto;margin:8px 0;font:12.5px/1.5 var(--mono);color:#d7dfe9}
.md code{font:12.5px/1.4 var(--mono);background:var(--card);border:1px solid var(--bd);padding:1px 4px;color:#edf1f7}
.md pre code{background:none;border:none;padding:0;font-size:inherit}
.md hr{border:none;border-top:1px solid var(--bd);margin:12px 0}
.md a{color:var(--txt);text-decoration:underline;text-decoration-color:var(--red);text-underline-offset:3px}
.md table{border-collapse:collapse;margin:8px 0;font:13px/1.4 var(--mono);width:auto;max-width:100%;display:block;overflow-x:auto}
.md th,.md td{border:1px solid var(--bd);padding:5px 9px;text-align:left}
.md th{background:var(--card);color:#f3f6fa}
.err{color:#f87171;font:13px/1.4 var(--mono);margin-top:6px}
details{color:var(--muted);font:13px/1.5 var(--mono);border-left:1px solid var(--bd);padding-left:10px;margin-bottom:8px;white-space:pre-wrap}
summary{cursor:pointer;color:var(--muted)}
summary:hover{color:var(--txt)}
.tool{font:12.5px/1.5 var(--mono);background:#090b0e;border:1px solid var(--bd);padding:8px 10px;margin-top:8px}
.tool b{color:var(--amber)}
.stats{color:var(--muted);font:12px/1.4 var(--mono);margin-top:8px;font-variant-numeric:tabular-nums}
form{display:flex;gap:8px;padding:12px 18px;border-top:1px solid var(--bd);max-width:896px;width:100%;margin:0 auto}
textarea{flex:1;font:14.5px/1.5 var(--sans);resize:none;height:64px;padding:8px 10px;border:1px solid var(--bd);background:var(--card);color:var(--txt)}
#loader{background:var(--card);color:var(--txt);border:1px solid #485161;width:min(460px,94vw);padding:20px}
#loader::backdrop{background:#0009}
#loader form,#loader label{display:grid;padding:0;border:0;gap:10px;min-width:0}
#loader form{gap:18px}
#loader select,#loader input{width:100%;padding:9px;min-width:0}
#loader output{font:13px/1.5 var(--mono);overflow-wrap:anywhere}
#loader .actions{display:flex;justify-content:flex-end;gap:8px}
#loader button:disabled{opacity:.5;cursor:wait}
</style></head><body>
<header>
<span class="brand"><img src="/favicon.svg" alt="" width="20" height="20"><b>scoria</b></span>
<nav class="nav" aria-label="Views"><a href="/" class="on">Chat</a><a href="/dashboard">Dashboard</a></nav>
<button type="button" id="openLoader">Model</button>
<label>thinking <select id="effort"><option value="none">off</option><option value="low">low</option><option value="medium" selected>high</option><option value="xhigh">xhigh</option></select></label>
<label>temp <input id="temp" type="number" step="0.1" min="0" value="0.7"></label>
<label>max tokens <input id="max" type="number" step="256" min="16" value="4096"></label>
<button id="clear" type="button">New chat</button>
</header>
<dialog id="loader" aria-labelledby="loaderTitle">
<form id="settings">
<strong id="loaderTitle">Model settings</strong>
<label>Model<select id="weights"></select></label>
<label>Or custom model path<input id="customPath" type="text" placeholder="/path/to/model.gguf or .scoria"></label>
<label>Context length (tokens)<input id="context" list="ctxSizes" type="number" min="256" max="1048576" required></label>
<datalist id="ctxSizes"><option value="2048">2K</option><option value="65536">64K</option><option value="262144">256K</option><option value="524288">512K</option></datalist>
<div id="nanoPanel" hidden>
<label>Speculative decoding<select id="nanoLookup"><option value="off">Off</option><option value="lookup">Prompt lookup (experimental)</option></select></label>
<small>Lookup tries repeated text. Longer contexts reserve more GPU memory and can slow down generation. 256K uses 5 GiB for attention, 512K uses 10 GiB.</small>
</div>
<label>KV cache precision<select id="precision"><option value="0">Auto</option><option value="8">8 bit</option><option value="16">16 bit</option></select></label>
<div id="draftPanel" hidden>
<label>Acceleration<select id="draftMode"></select></label>
<small id="draftHint"></small>
</div>
<output id="loadStatus" aria-live="polite"></output>
<div class="actions"><button type="button" id="closeLoader">Close</button><button class="primary" id="applyModel">Load model</button></div>
</form></dialog>
<div id="log"></div>
<form id="f"><textarea id="in" placeholder="Message (Enter to send, Shift+Enter for a new line)"></textarea>
<button class="primary" id="send">Send</button></form>
<script>
// ---- pure stream helpers (no DOM; tests/py/test_chat_ui.py runs this block under node) ----
// sseTake(buf) -> [dataStrings, rest]: complete SSE events in buf (LF or CRLF framed, multi-line data joined by \n)
function sseTake(buf){
  let hold='';if(buf.endsWith('\r')){hold='\r';buf=buf.slice(0,-1)}   // a CR whose LF is still in flight
  buf=buf.replace(/\r\n?/g,'\n');const out=[];let i;
  while((i=buf.indexOf('\n\n'))>=0){
    const blk=buf.slice(0,i);buf=buf.slice(i+2);
    const ls=blk.split('\n').filter(l=>l.startsWith('data:')).map(l=>l.slice(5).replace(/^ /,''));
    if(ls.length)out.push(ls.join('\n'))}
  return [out,buf+hold]}
function newState(){return {content:'',reasoning:'',tools:[],usage:null,finish:null,error:null,done:false,n:0}}
// applyEvent(state, data): folds one SSE data payload (a chat.completion.chunk, an error object, or [DONE]) into state
function applyEvent(s,data){
  data=data.trim();
  if(data==='[DONE]'){s.done=true;return s}
  let j;try{j=JSON.parse(data)}catch(e){return s}
  if(!j||typeof j!=='object')return s;
  if(j.error){s.error=typeof j.error==='string'?j.error:(j.error.message||JSON.stringify(j.error));return s}
  if(j.usage)s.usage=j.usage;
  const c=Array.isArray(j.choices)?j.choices[0]:null;if(!c)return s;
  if(c.finish_reason)s.finish=c.finish_reason;
  const d=c.delta||{};
  const r=typeof d.reasoning_content==='string'?d.reasoning_content:d.reasoning;
  if(typeof r==='string'&&r){s.reasoning+=r;s.n++}
  if(typeof d.content==='string'&&d.content){s.content+=d.content;s.n++}
  if(Array.isArray(d.tool_calls))for(const t of d.tool_calls){
    if(!t||typeof t!=='object')continue;
    let k=Number.isInteger(t.index)?t.index:(t.id?s.tools.findIndex(x=>x&&x.id===t.id):-1);
    if(k<0)k=s.tools.length;
    const x=s.tools[k]||(s.tools[k]={id:'',type:'function',function:{name:'',arguments:''}});
    if(t.id)x.id=t.id;if(t.type)x.type=t.type;
    const f=t.function||{};
    if(typeof f.name==='string'&&f.name)x.function.name=f.name;
    if(typeof f.arguments==='string')x.function.arguments+=f.arguments;
    else if(f.arguments&&typeof f.arguments==='object')x.function.arguments+=JSON.stringify(f.arguments);
    s.n++}
  return s}
function toolCalls(s){return s.tools.filter(Boolean)}
function fmtTool(t){let a=t.function.arguments;try{a=JSON.stringify(JSON.parse(a),null,2)}catch(e){}
  return t.function.name+'('+a+')'}
function assistantMessage(s){const m={role:'assistant',content:s.content},tc=toolCalls(s);
  if(tc.length)m.tool_calls=tc;return m}
function statsLine(s,t0,tFirst,t1){
  const u=s.usage,n=u&&Number.isFinite(u.completion_tokens)?u.completion_tokens:s.n,gen=(t1-(tFirst??t1))/1000;
  const cached=u&&u.prompt_tokens_details&&u.prompt_tokens_details.cached_tokens;
  return (u&&Number.isFinite(u.prompt_tokens)?u.prompt_tokens+' prompt tok ('+(cached||0)+' cached) · ':'')+
    'first token '+(((tFirst??t1)-t0)/1000).toFixed(2)+' s · '+n+' tok · '+(gen>0?(n/gen).toFixed(1):'–')+' tok/s'+
    (s.finish==='length'?' · truncated (max tokens)':'')+(s.finish==='tool_calls'?' · tool call':'')}
function escHtml(s){return String(s==null?'':s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function renderInline(s){
  const codes=[];
  s=escHtml(s).replace(/`([^`\n]+)`/g,(_,c)=>{codes.push(c);return '\x00C'+(codes.length-1)+'\x00'});
  s=s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,'<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
  s=s.replace(/\*\*([^*]+)\*\*/g,'<strong>$1</strong>').replace(/__([^_]+)__/g,'<strong>$1</strong>');
  s=s.replace(/(^|[^*])\*([^*\n]+)\*/g,'$1<em>$2</em>');
  return s.replace(/\x00C(\d+)\x00/g,(_,i)=>'<code>'+codes[+i]+'</code>')}
function renderMd(src){
  if(!src)return '';
  const lines=String(src).replace(/\r\n?/g,'\n').split('\n');
  let out=[],i=0;
  while(i<lines.length){
    const l=lines[i];
    const fm=l.match(/^```([\w.+-]*)/);
    if(fm){
      const code=[];i++;
      while(i<lines.length&&!/^```\s*$/.test(lines[i])){code.push(lines[i]);i++}
      if(i<lines.length)i++;
      out.push('<pre><code>'+escHtml(code.join('\n'))+'</code></pre>');continue}
    if(/^\s*$/.test(l)){i++;continue}
    if(/^\s*([-*_])\1\1+\s*$/.test(l)){out.push('<hr>');i++;continue}
    const hm=l.match(/^(#{1,4})\s+(.+)$/);
    if(hm){const n=hm[1].length;out.push('<h'+n+'>'+renderInline(hm[2])+'</h'+n+'>');i++;continue}
    if(l.startsWith('>')){
      const bq=[];while(i<lines.length&&lines[i].startsWith('>')){bq.push(lines[i].replace(/^>\s?/,''));i++}
      out.push('<blockquote>'+bq.map(renderInline).join('<br>')+'</blockquote>');continue}
    if(/^\s*[-*+]\s+/.test(l)){
      const it=[];while(i<lines.length&&/^\s*[-*+]\s+/.test(lines[i])){it.push('<li>'+renderInline(lines[i].replace(/^\s*[-*+]\s+/,''))+'</li>');i++}
      out.push('<ul>'+it.join('')+'</ul>');continue}
    if(/^\s*\d+\.\s+/.test(l)){
      const it=[];while(i<lines.length&&/^\s*\d+\.\s+/.test(lines[i])){it.push('<li>'+renderInline(lines[i].replace(/^\s*\d+\.\s+/,''))+'</li>');i++}
      out.push('<ol>'+it.join('')+'</ol>');continue}
    if(l.includes('|')&&i+1<lines.length&&/^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i+1])){
      const row=r=>r.trim().replace(/^\|/,'').replace(/\|$/,'').split('|').map(c=>renderInline(c.trim()));
      const hdr=row(l);i+=2;const body=[];
      while(i<lines.length&&lines[i].includes('|')&&!/^\s*$/.test(lines[i])){body.push(row(lines[i]));i++}
      out.push('<table><thead><tr>'+hdr.map(c=>'<th>'+c+'</th>').join('')+'</tr></thead><tbody>'+
        body.map(r=>'<tr>'+r.map(c=>'<td>'+c+'</td>').join('')+'</tr>').join('')+'</tbody></table>');continue}
    const p=[];
    while(i<lines.length&&!/^\s*$/.test(lines[i])&&!/^(```|#{1,4}\s|>|\s*[-*+]\s|\s*\d+\.\s|\s*([-*_])\2\2+\s*$)/.test(lines[i])){p.push(lines[i]);i++}
    out.push('<p>'+p.map(renderInline).join('<br>')+'</p>')}
  return out.join('')}
function loaderPayload(modelVal,customPath,ctxVal,kvVal){
  const p=String(customPath||'').trim(),cfg={ctx:Number(ctxVal),kv:Number(kvVal)};
  if(p){cfg.path=p;return cfg}
  cfg.model=Number(modelVal);return cfg}
function shouldAutoOpenLoader(data){
  return !!(data&&data.loaded===false&&Number(data.model)<0)}
function syncArchBounds(arch,ctxVal,kvVal){
  if(arch==='nemochonk')return {ctx:Math.min(Number(ctxVal)||2048,524288),kv:0,max:524288};
  return {ctx:Number(ctxVal)||65536,kv:Number(kvVal)||0,max:1048576}}
// ---- end pure stream helpers ----
if(typeof document!=='undefined'){
const log=document.getElementById('log'),inp=document.getElementById('in'),send=document.getElementById('send');
let history=[],busy=false,ctl=null,chatGen=0;
const byId=id=>document.getElementById(id);
const loader=byId('loader'),weights=byId('weights'),customPath=byId('customPath'),context=byId('context'),
  precision=byId('precision'),loadStatus=byId('loadStatus'),applyModel=byId('applyModel');
const draftMode=byId('draftMode'),draftPanel=byId('draftPanel');
let loading=false,modelArches=[],loaderState={};
function updateDraftHint(){
  const files=loaderState.drafters?.[weights.value]||[];
  const custom=customPath.value.trim();
  const ambiguous=!custom&&files.length>1&&draftMode.value==='auto';
  applyModel.disabled=loading||ambiguous;
  byId('draftHint').textContent=draftMode.value==='off'?'Standard decoding uses less GPU memory.':
    custom?'Checks for a DFlash file alongside Glimmer when loading.':
    ambiguous?'Choose a DFlash file or select Off.':
    !files.length?'Standard decoding. To enable DFlash, put the matching drafter GGUF beside the model.':
    'Will use '+(draftMode.value==='auto'?files[0]:draftMode.value);
}
draftMode.onchange=updateDraftHint;
function applyArchForSelection(){
  const idx=Number(weights.value),arch=(!customPath.value.trim()&&idx>=0&&idx<modelArches.length)?modelArches[idx]:'';
  byId('nanoPanel').hidden=arch!=='nemochonk';
  byId('nanoLookup').value=idx===loaderState.model&&loaderState.nano_lookup?'lookup':'off';
  precision.options[1].disabled=precision.options[2].disabled=arch==='nemochonk';
  draftPanel.hidden=!loaderState.web_drafting||!(arch==='muse-glimmer'||customPath.value.trim());
  const files=customPath.value.trim()?[]:loaderState.drafters?.[idx]||[];
  draftMode.replaceChildren(new Option('Automatic (recommended)','auto'),
    ...files.map(f=>new Option(f,f)),new Option('Off','off'));
  if(!customPath.value.trim()&&idx===loaderState.model)draftMode.value=loaderState.draft_mode||'auto';
  updateDraftHint();
  const b=syncArchBounds(arch,context.value,precision.value);
  context.max=String(b.max);
  if(arch==='nemochonk'){context.value=String(b.ctx);precision.value='0'}
}
function applyLoaderData(data,clearPath){
  loaderState=data;
  const list=Array.isArray(data.models)?data.models:[];
  modelArches=Array.isArray(data.arches)?data.arches:[];
  weights.replaceChildren(...list.map((name,i)=>new Option(name,i)));
  if(data.model>=0&&data.model<list.length)weights.value=data.model;
  else if(list.length)weights.value=0;
  context.value=data.ctx;precision.value=data.kv;
  if(clearPath)customPath.value='';
  if(shouldAutoOpenLoader(data)){
    applyArchForSelection();
    loadStatus.className='';
    loadStatus.textContent=list.length?'Select a model to load (or enter a custom path).':'No models found automatically. Enter a custom model path to load.';
    byId('openLoader').textContent='Select model';
    byId('openLoader').title='No model loaded';
  }else{
    applyArchForSelection();
    loadStatus.className='';
    loadStatus.textContent=(data.loaded?'Loaded':'Unloaded')+' · '+data.ctx.toLocaleString()+' tokens. Changes apply to all chats.';
    const glimmer=data.loaded&&data.arch==='muse-glimmer'&&data.web_drafting;
    if(data.loaded&&data.nano_lookup)loadStatus.textContent+=' Prompt lookup enabled.';
    if(glimmer)loadStatus.textContent+=data.drafter?' DFlash loaded · '+data.drafter:' DFlash is off.';
    byId('openLoader').textContent=glimmer?(data.drafter?'Model · DFlash':'Model · Standard'):'Model';
    byId('openLoader').title=list[data.model]||'';
  }
}
async function modelSettings(save){
  if(loading)return;
  let editable=save;
  loading=true;
  const config=save?loaderPayload(weights.value,customPath.value,context.value,precision.value):null;
  if(save&&!byId('nanoPanel').hidden)config.nano_lookup=byId('nanoLookup').value==='lookup';
  if(save&&!draftPanel.hidden)config.draft_mode=draftMode.value;
  if(save&&!config.path&&(!Number.isInteger(config.model)||config.model<0)){
    loading=false;
    loadStatus.className='err';
    loadStatus.textContent='Select a model or enter a custom model path.';
    return;
  }
  for(const field of [weights,customPath,context,precision,draftMode,byId('nanoLookup'),applyModel])field.disabled=true;
  loadStatus.className='';
  loadStatus.textContent=save?'Loading model…':'Reading settings…';
  try{
    const r=await fetch('/v1/scoria/loader',save?{method:'POST',headers:{'Content-Type':'application/json','X-Scoria-Loader':'1'},
      body:JSON.stringify(config)}:{cache:'no-store'});
    const data=await r.json();
    if(!r.ok)throw Error(data.error?.message||'Model loader unavailable on this server.');
    applyLoaderData(data,save);
    editable=true;
  }catch(err){
    loadStatus.className='err';loadStatus.textContent=err.message;
  }finally{
    loading=false;
    for(const field of [weights,customPath,context,precision,draftMode,byId('nanoLookup'),applyModel])field.disabled=!editable;
    if(editable)updateDraftHint();
  }
}
byId('openLoader').onclick=()=>{loader.showModal();modelSettings(false)};
byId('closeLoader').onclick=()=>loader.close();
weights.onchange=()=>applyArchForSelection();
customPath.oninput=()=>applyArchForSelection();
byId('settings').onsubmit=e=>{e.preventDefault();modelSettings(true)};
(async()=>{
  try{
    const r=await fetch('/v1/scoria/loader',{cache:'no-store'});
    if(!r.ok)return;
    const data=await r.json();
    applyLoaderData(data,false);
    if(shouldAutoOpenLoader(data)){
      if(!loader.open)loader.showModal();
    }
  }catch(_){}
})();
function el(cls){const d=document.createElement('div');d.className='msg '+cls;log.appendChild(d);return d}
document.getElementById('clear').onclick=()=>{chatGen++;if(ctl)ctl.abort();history=[];log.innerHTML=''};
inp.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();document.getElementById('f').requestSubmit()}});
document.getElementById('f').onsubmit=async e=>{
  e.preventDefault();
  if(busy){ctl&&ctl.abort();return}
  const text=inp.value.trim();if(!text)return;inp.value='';
  const gen=chatGen;
  el('user').textContent=text;history.push({role:'user',content:text});
  const box=el('bot'),det=document.createElement('details'),sum=document.createElement('summary'),th=document.createElement('div'),
    out=document.createElement('div'),tools=document.createElement('div'),st=document.createElement('div');
  sum.textContent='thinking…';det.append(sum,th);out.className='md';st.className='stats';box.append(det,out,tools,st);det.style.display='none';
  busy=true;send.textContent='Stop';ctl=new AbortController();
  const s=newState();let t0=performance.now(),tFirst=null,nTools=0;
  const render=()=>{
    if(gen!==chatGen)return;
    if(s.reasoning){det.style.display='';th.textContent=s.reasoning}
    out.innerHTML=renderMd(s.content)+(s.error?'<div class="err">[error: '+escHtml(s.error)+']</div>':'');
    const tc=toolCalls(s);
    while(nTools<tc.length){const d=document.createElement('div');d.className='tool';tools.appendChild(d);nTools++}
    tc.forEach((t,i)=>{const d=tools.children[i];d.textContent='';const b=document.createElement('b');b.textContent='tool call ';
      d.append(b,document.createTextNode(fmtTool(t)))});
    if(s.n&&tFirst===null)tFirst=performance.now();
    log.scrollTop=log.scrollHeight};
  try{
    const r=await fetch('/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},signal:ctl.signal,
      body:JSON.stringify({messages:history,stream:true,reasoning_effort:document.getElementById('effort').value,
        temperature:+document.getElementById('temp').value,max_tokens:+document.getElementById('max').value})});
    if(!r.ok)throw new Error(r.status+' '+await r.text());
    const rd=r.body.getReader(),dec=new TextDecoder();let buf='';
    for(;;){const {value,done}=await rd.read();
      buf+=done?dec.decode()+'\n\n':dec.decode(value,{stream:true});   // flush a final event lacking its blank line
      const [evs,rest]=sseTake(buf);buf=rest;
      for(const ev of evs)applyEvent(s,ev);
      if(evs.length)render();
      if(done)break}
  }catch(err){if(err.name!=='AbortError'&&gen===chatGen){s.error=err.message;render()}}
  finally{
    if(gen===chatGen){
      try{sum.textContent='thinking ('+s.reasoning.length+' chars)';st.textContent=statsLine(s,t0,tFirst,performance.now())}catch(e){}
      if(s.content||toolCalls(s).length)history.push(assistantMessage(s));
    }
    busy=false;send.textContent='Send';ctl=null}};
}
</script></body></html>"""

HTML = PAGE
PAGE_PATHS = ("/", "/index.html", "/chat")
FORWARD_HEADERS = ("Content-Type", "Authorization", "Accept", "X-Scoria-Loader")


def normalize_v1_path(raw_path):
    """Normalize a request path and return (norm_path, query) iff it stays strictly under /v1/."""
    sp = urllib.parse.urlsplit(raw_path)
    norm = posixpath.normpath(urllib.parse.unquote(sp.path))
    if not norm.startswith("/v1/"):
        return None, ""
    return norm, sp.query


def proxy_v1(handler, backend, method, norm_path, query=""):
    """Stream a /v1/* request from `handler` to `backend`, aborting backend on client disconnect."""
    be = urllib.parse.urlparse(backend)
    conn_cls = http.client.HTTPSConnection if be.scheme == "https" else http.client.HTTPConnection
    prefix = be.path.rstrip("/")
    body = handler.rfile.read(int(handler.headers.get("Content-Length", 0) or 0))
    hdrs = {k: handler.headers[k] for k in FORWARD_HEADERS if handler.headers.get(k)}
    hdrs.setdefault("Content-Type", "application/json")
    target = prefix + norm_path + (f"?{query}" if query else "")
    c = conn_cls(be.hostname, be.port, timeout=3600)
    try:
        c.request(method, target, body=body or None, headers=hdrs)
        r = c.getresponse()
    except (OSError, http.client.HTTPException) as e:
        c.close()
        msg = json.dumps({"error": {"message": f"backend {backend} unreachable: {e}", "type": "proxy_error"}})
        b = msg.encode()
        handler.send_response(502)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(b)))
        handler.end_headers()
        handler.wfile.write(b)
        return
    handler.send_response(r.status)
    handler.send_header("Content-Type", r.getheader("Content-Type", "application/json"))
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("Transfer-Encoding", "chunked")
    handler.end_headers()
    try:
        while True:
            try:
                chunk = r.read1(65536)
            except (OSError, http.client.HTTPException):
                chunk = b""   # backend died mid-stream: end our response cleanly instead of resetting
            if not chunk:
                break
            handler.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
            handler.wfile.flush()
        handler.wfile.write(b"0\r\n\r\n")
    except (BrokenPipeError, ConnectionResetError):
        handler.close_connection = True   # browser pressed Stop; closing c below tells the backend to stop too
    finally:
        c.close()


def make_handler(backend):
    """Request handler class serving PAGE, /favicon.svg, and proxying /v1/* to `backend`."""
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _send(self, status, body, ctype):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            sp = urllib.parse.urlsplit(self.path)
            raw_path = urllib.parse.unquote(sp.path)
            if raw_path.startswith("/v1/"):
                v1_path, query = normalize_v1_path(self.path)
                if v1_path is None:
                    return self._send(404, b"not found\n", "text/plain; charset=utf-8")
                return proxy_v1(self, backend, "GET", v1_path, query)
            norm = posixpath.normpath(raw_path)
            if norm == "/favicon.svg":
                return self._send(200, logo_svg(), "image/svg+xml")
            if norm in PAGE_PATHS:
                return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            self._send(404, b"not found\n", "text/plain; charset=utf-8")

        def do_POST(self):
            v1_path, query = normalize_v1_path(self.path)
            if v1_path is None:
                return self._send(404, b"not found\n", "text/plain; charset=utf-8")
            proxy_v1(self, backend, "POST", v1_path, query)

    return H


def make_server(host, port, backend):
    return ThreadingHTTPServer((host, port), make_handler(backend))


def build_parser():
    ap = argparse.ArgumentParser(
        description="Minimal browser chat UI proxying /v1/* to a running scoria server.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--port", type=int, default=8092, help="HTTP listen port for the chat UI")
    ap.add_argument("--host", default="127.0.0.1", help="HTTP bind address")
    ap.add_argument("--backend", default="http://127.0.0.1:8090", help="base URL of the serve.py server")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    srv = make_server(a.host, a.port, a.backend)
    print(f"scoria chat on http://{a.host}:{a.port}/ -> {a.backend}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
