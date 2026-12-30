"""Compare local Glimmer servers serially, using raw token IDs and cold prefixes."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import time
import urllib.request


def http(port, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{port}/{path}", data,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as res:
        return json.load(res)


def scoria(proc, ids, n):
    print(f"G {n} 0 1 64 42 0 {len(ids)}", *ids, file=proc.stdin, flush=True)
    tokens = []
    for line in proc.stdout:
        tag, *parts = line.split()
        if tag == 'R':
            reused, count, pp = map(float, parts)
        elif tag == 'T':
            tokens.extend(map(int, parts))
        elif tag == 'D':
            reason, total, ms, rounds, drafts, accepted = parts
            if reason != 'length' or len(tokens) != n or int(total) != n:
                raise RuntimeError(line)
            return dict(prompt_n=count, cached=reused, prompt_ms=pp, decode_ms=float(ms),
                        tokens=tokens, rounds=int(rounds), drafts=int(drafts), accepted=int(accepted))
        elif tag == 'E':
            raise RuntimeError(line)
    raise RuntimeError("Scoria exited before completion")


def llama(port, ids, n):
    res = http(port, 'completion', dict(prompt=ids, n_predict=n, temperature=0,
               seed=42, ignore_eos=True, cache_prompt=False, return_tokens=True,
               stream=False, top_k=1))
    t = res['timings']
    if t['predicted_n'] != n:
        raise RuntimeError(str(t))
    return dict(prompt_n=t['prompt_n'], cached=t.get('cache_n', 0),
                prompt_ms=t['prompt_ms'], decode_ms=t['predicted_ms'],
                tokens=res.get('tokens', []), drafts=t.get('draft_n'),
                accepted=t.get('draft_n_accepted'))


def run(args, engine, binary, draft, prompts):
    native = engine == 'scoria'
    if native:
        cmd = [binary, args.model, '--ctx', str(args.ctx)]
        if draft:
            cmd += ['--dflash', args.draft]
    else:
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        cmd = [binary, '-m', args.model, '-c', str(args.ctx), '-np', '1',
               '-ngl', 'all', '-fa', 'on', '-ub', '256', '--no-cache-prompt',
               '--port', str(port), '--host', '127.0.0.1', '--no-warmup']
        if engine == 'avalon' and args.avalon_pre:
            # Raw integer prompts bypass text segmentation. Older Avalon
            # builds reject Inkling2 even before receiving a token array.
            cmd += ['--override-kv', 'tokenizer.ggml.pre=str:' + args.avalon_pre]
        if draft:
            cmd += ['--spec-type', 'draft-dflash', '-md', args.draft,
                    '--spec-draft-n-max', '15', '--spec-draft-ngl', 'all']
    label = engine + ('-draft' if draft else '-plain')
    print(label, flush=True)
    with (args.out / (label + '.log')).open('w') as log:
        print(cmd, file=log, flush=True)
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, text=True, stderr=log,
                                stdout=subprocess.PIPE if native else log)
        try:
            if not native:
                deadline = time.monotonic() + 180
                while True:
                    if proc.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError(f"server startup failed, see {log.name}")
                    try:
                        if http(port, 'health').get('status') == 'ok':
                            break
                    except OSError:
                        pass
                    time.sleep(.25)
            request = (lambda ids, n: scoria(proc, ids, n)) if native else (
                lambda ids, n: llama(port, ids, n))
            request(prompts[0][:128], 32)
            with (args.out / (label + '.jsonl')).open('w') as out:
                for ids in prompts:
                    for i in range(args.runs):
                        if native:
                            # Replace the live prefix with one unrelated token.
                            request([(ids[0] + 1) % 1000], 1)
                        start = time.perf_counter()
                        row = request(ids, args.gen)
                        row['wall_ms'] = (time.perf_counter() - start) * 1000
                        if row['prompt_n'] != len(ids) or row['cached']:
                            raise RuntimeError(f"unexpected prompt reuse or length: {row['prompt_n']}")
                        row.update(engine=label, run=i, gen=args.gen,
                                   pp=len(ids)*1000/row['prompt_ms'],
                                   tg=(args.gen-1)*1000/row['decode_ms'])
                        print(json.dumps(row), file=out, flush=True)
                        print(len(ids), i, round(row['pp'],1), round(row['tg'],1),
                              round(row['wall_ms']), row['drafts'], row['accepted'], flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', required=True)
    ap.add_argument('--draft', required=True)
    ap.add_argument('--engine', action='append', required=True, help='scoria=PATH or FORK=PATH')
    ap.add_argument('--ids', nargs='+', required=True, type=Path)
    ap.add_argument('--runs', default=3, type=int)
    ap.add_argument('--gen', default=128, type=int)
    ap.add_argument('--ctx', default=9216, type=int)
    ap.add_argument('--avalon-pre', help='override Avalon pre-tokenizer for ID-only tests')
    ap.add_argument('--mode', choices=['plain', 'draft', 'both'], default='both')
    ap.add_argument('--out', required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    prompts = [[int(v) for v in p.read_text().strip().split(',')] for p in args.ids]
    if args.gen < 2 or args.runs < 1 or max(map(len, prompts)) + args.gen >= args.ctx:
        ap.error("check prompt length, generation count, runs and context")
    failed = []
    for spec in args.engine:
        engine, binary = spec.split('=', 1)
        for draft in (False, True):
            if args.mode not in ('both', 'draft' if draft else 'plain'):
                continue
            try:
                run(args, engine, binary, draft, prompts)
            except Exception as exc:
                failed.append((engine, draft, str(exc)))
                print(failed[-1], flush=True)
    if failed:
        raise SystemExit(str(failed))
