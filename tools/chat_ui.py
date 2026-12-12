#!/usr/bin/env python3
"""Minimal browser chat for a running scoria server (tools/serve.py).

usage: chat_ui.py [--port 8092] [--host 127.0.0.1] [--backend http://127.0.0.1:8090]
Serves one page at / and passes /v1/* through to the backend (same origin, so no CORS), streaming as it arrives.
The page renders streamed `reasoning_content` (collapsible), `content`, and `tool_calls` deltas (merged by index,
arguments concatenated as OpenAI streams them). Importing this module has no side effects (tests rely on it).
"""
import argparse, http.client, json, posixpath, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>scoria chat</title>
<style>
:root{color-scheme:light dark;--bg:#fff;--fg:#1d1d1f;--mute:#6e6e73;--line:#d9d9de;--me:#eef1f6;--acc:#2b5fd9}
@media (prefers-color-scheme:dark){:root{--bg:#161618;--fg:#ececee;--mute:#9a9aa2;--line:#33333a;--me:#23262d;--acc:#7aa2ff}}
*{box-sizing:border-box}body{margin:0;font:15px/1.55 system-ui,sans-serif;background:var(--bg);color:var(--fg);display:flex;flex-direction:column;height:100vh}
header{display:flex;gap:12px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--line);flex-wrap:wrap}
header b{margin-right:auto}label{color:var(--mute);font-size:13px}select,input{font:inherit;font-size:13px;background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:3px 6px}
input[type=number]{width:64px}button{font:inherit;border:1px solid var(--line);background:var(--bg);color:var(--fg);border-radius:8px;padding:6px 14px;cursor:pointer}
button.primary{background:var(--acc);border-color:var(--acc);color:#fff}
#log{flex:1;overflow-y:auto;padding:20px 16px}.msg{max-width:820px;margin:0 auto 18px;white-space:pre-wrap;word-wrap:break-word}
.user{background:var(--me);border-radius:10px;padding:10px 14px}
details{color:var(--mute);font-size:13px;margin-bottom:6px}summary{cursor:pointer}
.tool{font:13px/1.45 ui-monospace,monospace;border:1px solid var(--line);border-radius:8px;padding:6px 10px;margin-top:6px}
.tool b{color:var(--acc)}
.stats{color:var(--mute);font-size:12px;margin-top:6px;font-variant-numeric:tabular-nums}
form{display:flex;gap:8px;padding:12px 16px;border-top:1px solid var(--line);max-width:852px;width:100%;margin:0 auto}
textarea{flex:1;font:inherit;resize:none;height:64px;padding:8px 10px;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--fg)}
</style></head><body>
<header><b>scoria chat</b>
<label>thinking <select id="effort"><option value="none">off</option><option value="low">low</option><option value="medium" selected>high</option><option value="xhigh">xhigh</option></select></label>
<label>temp <input id="temp" type="number" step="0.1" min="0" value="0.7"></label>
<label>max tokens <input id="max" type="number" step="256" min="16" value="4096"></label>
<button id="clear" type="button">New chat</button></header>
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
// ---- end pure stream helpers ----
if(typeof document!=='undefined'){
const log=document.getElementById('log'),inp=document.getElementById('in'),send=document.getElementById('send');
let history=[],busy=false,ctl=null,chatGen=0;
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
  sum.textContent='thinking…';det.append(sum,th);st.className='stats';box.append(det,out,tools,st);det.style.display='none';
  busy=true;send.textContent='Stop';ctl=new AbortController();
  const s=newState();let t0=performance.now(),tFirst=null,nTools=0;
  const render=()=>{
    if(gen!==chatGen)return;
    if(s.reasoning){det.style.display='';th.textContent=s.reasoning}
    out.textContent=s.content+(s.error?(s.content?'\n':'')+'[error: '+s.error+']':'');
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

PAGE_PATHS = ("/", "/index.html")
FORWARD_HEADERS = ("Content-Type", "Authorization", "Accept")


def make_handler(backend):
    """Request handler class serving PAGE and proxying /v1/* to `backend` (e.g. http://127.0.0.1:8090)."""
    be = urllib.parse.urlparse(backend)
    conn_cls = http.client.HTTPSConnection if be.scheme == "https" else http.client.HTTPConnection
    prefix = be.path.rstrip("/")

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

        def _norm_path(self):
            sp = urllib.parse.urlsplit(self.path)
            raw = urllib.parse.unquote(sp.path)
            return posixpath.normpath(raw), sp.query

        def do_GET(self):
            path, query = self._norm_path()
            if path.startswith("/v1/"):
                return self._proxy("GET", path, query)
            if path in PAGE_PATHS:
                return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            self._send(404, b"not found\n", "text/plain; charset=utf-8")

        def do_POST(self):
            path, query = self._norm_path()
            if not path.startswith("/v1/"):
                return self._send(404, b"not found\n", "text/plain; charset=utf-8")
            self._proxy("POST", path, query)

        def _proxy(self, method, norm_path, query=""):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))
            hdrs = {k: self.headers[k] for k in FORWARD_HEADERS if self.headers.get(k)}
            hdrs.setdefault("Content-Type", "application/json")
            target = prefix + norm_path + (f"?{query}" if query else "")
            c = conn_cls(be.hostname, be.port, timeout=3600)
            try:
                c.request(method, target, body=body or None, headers=hdrs)
                r = c.getresponse()
            except (OSError, http.client.HTTPException) as e:
                c.close()
                msg = json.dumps({"error": {"message": f"backend {backend} unreachable: {e}", "type": "proxy_error"}})
                return self._send(502, msg.encode(), "application/json")
            self.send_response(r.status)
            self.send_header("Content-Type", r.getheader("Content-Type", "application/json"))
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            try:
                while True:
                    try:
                        chunk = r.read1(65536)
                    except (OSError, http.client.HTTPException):
                        chunk = b""   # backend died mid-stream: end our response cleanly instead of resetting
                    if not chunk:
                        break
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True   # browser pressed Stop; closing c below tells the backend to stop too
            finally:
                c.close()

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
