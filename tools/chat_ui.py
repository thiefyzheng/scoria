#!/usr/bin/env python3
"""Minimal browser chat for a running scoria server (tools/serve.py).

usage: chat_ui.py [--port 8092] [--backend http://127.0.0.1:8090]
Serves one page at / and passes /v1/* through to the backend (same origin, so no CORS), streaming as it arrives.
"""
import argparse, http.client, urllib.parse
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
const log=document.getElementById('log'),inp=document.getElementById('in'),send=document.getElementById('send');
let history=[],busy=false,ctl=null;
function el(cls){const d=document.createElement('div');d.className='msg '+cls;log.appendChild(d);return d}
document.getElementById('clear').onclick=()=>{if(ctl)ctl.abort();history=[];log.innerHTML=''};
inp.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();document.getElementById('f').requestSubmit()}});
document.getElementById('f').onsubmit=async e=>{
  e.preventDefault();
  if(busy){ctl&&ctl.abort();return}
  const text=inp.value.trim();if(!text)return;inp.value='';
  el('user').textContent=text;history.push({role:'user',content:text});
  const box=el('bot'),det=document.createElement('details'),sum=document.createElement('summary'),th=document.createElement('div'),out=document.createElement('div'),st=document.createElement('div');
  sum.textContent='thinking…';det.append(sum,th);st.className='stats';box.append(det,out,st);det.style.display='none';
  busy=true;send.textContent='Stop';ctl=new AbortController();
  let content='',reasoning='',ntok=0,t0=performance.now(),tFirst=null,usage=null;
  try{
    const r=await fetch('/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},signal:ctl.signal,
      body:JSON.stringify({messages:history,stream:true,reasoning_effort:document.getElementById('effort').value,
        temperature:+document.getElementById('temp').value,max_tokens:+document.getElementById('max').value})});
    if(!r.ok)throw new Error(r.status+' '+await r.text());
    const rd=r.body.getReader(),dec=new TextDecoder();let buf='';
    for(;;){const {value,done}=await rd.read();if(done)break;buf+=dec.decode(value,{stream:true});
      let i;while((i=buf.indexOf('\n\n'))>=0){const line=buf.slice(0,i).trim();buf=buf.slice(i+2);
        if(!line.startsWith('data:'))continue;const data=line.slice(5).trim();if(data==='[DONE]')continue;
        const j=JSON.parse(data);if(j.usage)usage=j.usage;const d=(j.choices[0]||{}).delta||{};
        if(d.reasoning_content){reasoning+=d.reasoning_content;det.style.display='';th.textContent=reasoning;ntok++;tFirst??=performance.now()}
        if(d.content){content+=d.content;out.textContent=content;ntok++;tFirst??=performance.now()}
        log.scrollTop=log.scrollHeight}}
  }catch(err){if(err.name!=='AbortError')out.textContent+='\n[error: '+err.message+']'}
  const t1=performance.now(),n=usage?usage.completion_tokens:ntok,gen=(t1-(tFirst??t1))/1000;
  sum.textContent='thinking ('+reasoning.length+' chars)';
  st.textContent=(usage?usage.prompt_tokens+' prompt tok ('+usage.prompt_tokens_details.cached_tokens+' cached) · ':'')+
    'first token '+(((tFirst??t1)-t0)/1000).toFixed(2)+' s · '+n+' tok · '+(gen>0?(n/gen).toFixed(1):'–')+' tok/s';
  history.push({role:'assistant',content});busy=false;send.textContent='Send';ctl=null};
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8092)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--backend", default="http://127.0.0.1:8090")
    a = ap.parse_args()
    be = urllib.parse.urlparse(a.backend)

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path.startswith("/v1/"):
                return self._proxy("GET")
            b = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_POST(self):
            self._proxy("POST")

        def _proxy(self, method):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))
            c = http.client.HTTPConnection(be.hostname, be.port, timeout=3600)
            c.request(method, self.path, body=body or None, headers={"Content-Type": "application/json"})
            r = c.getresponse()
            self.send_response(r.status)
            self.send_header("Content-Type", r.getheader("Content-Type", "application/json"))
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            try:
                while True:
                    chunk = r.read1(65536)
                    if not chunk:
                        break
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass   # the browser stopped the request (Stop button); the backend finishes on its own
            finally:
                c.close()

    print(f"scoria chat on http://{a.host}:{a.port}/ -> {a.backend}", flush=True)
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()


if __name__ == "__main__":
    main()
