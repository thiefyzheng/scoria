"""Lightweight GGUF tokenizer + Jinja2 chat template loader for Scoria (e.g. Muse Glimmer 1.5).

Reads `tokenizer.ggml.tokens`, `tokenizer.ggml.merges`, `tokenizer.ggml.token_type`,
`tokenizer.chat_template`, and special token IDs directly from a GGUF file without requiring
a separate Hugging Face checkpoint directory.
"""
import json
import struct
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Regex, Tokenizer, models, pre_tokenizers, decoders


def peek_gguf_arch(path: str) -> str:
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return ""
            ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
            for _ in range(nkv):
                k = f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", errors="replace")
                vt = struct.unpack("<I", f.read(4))[0]
                if k == "general.architecture" and vt == 8:
                    return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", errors="replace")
                _skip_val(f, vt)
    except Exception:
        return ""
    return ""


def _skip_val(f, vt):
    if vt in (0, 1, 7):
        f.seek(1, 1)
    elif vt in (2, 3):
        f.seek(2, 1)
    elif vt in (4, 5, 6):
        f.seek(4, 1)
    elif vt in (10, 11, 12):
        f.seek(8, 1)
    elif vt == 8:
        f.seek(struct.unpack("<Q", f.read(8))[0], 1)
    elif vt == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}.get(et)
        if sz:
            f.seek(cnt * sz, 1)
        else:
            for _ in range(cnt):
                _skip_val(f, et)


def _read_val(f, vt):
    if vt == 0: return struct.unpack("<B", f.read(1))[0]
    if vt == 1: return struct.unpack("<b", f.read(1))[0]
    if vt == 2: return struct.unpack("<H", f.read(2))[0]
    if vt == 3: return struct.unpack("<h", f.read(2))[0]
    if vt == 4: return struct.unpack("<I", f.read(4))[0]
    if vt == 5: return struct.unpack("<i", f.read(4))[0]
    if vt == 6: return struct.unpack("<f", f.read(4))[0]
    if vt == 7: return struct.unpack("<?", f.read(1))[0]
    if vt == 8: return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", errors="replace")
    if vt == 10: return struct.unpack("<Q", f.read(8))[0]
    if vt == 11: return struct.unpack("<q", f.read(8))[0]
    if vt == 12: return struct.unpack("<d", f.read(8))[0]
    if vt == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        return [_read_val(f, et) for _ in range(cnt)]
    raise ValueError(f"unknown GGUF type {vt}")


# Inkling2 uses the GPT-4o split pattern before byte encoding.
_INKLING2_SPLIT = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


_TEKKEN_NUM3 = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


class GgufTokenizer:
    def __init__(self, gguf_path: str):
        want = {
            "general.architecture",
            "general.name",
            "tokenizer.ggml.pre",
            "tokenizer.ggml.tokens",
            "tokenizer.ggml.merges",
            "tokenizer.ggml.token_type",
            "tokenizer.chat_template",
            "tokenizer.ggml.bos_token_id",
            "tokenizer.ggml.eos_token_id",
            "tokenizer.ggml.eot_token_id",
            "tokenizer.ggml.add_bos_token",
            "general.sampling.temp",
            "general.sampling.top_p",
            "general.sampling.top_k",
        }
        meta = {}
        with open(gguf_path, "rb") as f:
            assert f.read(4) == b"GGUF", "not a GGUF file"
            ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
            for _ in range(nkv):
                k = f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", errors="replace")
                vt = struct.unpack("<I", f.read(4))[0]
                if k in want:
                    meta[k] = _read_val(f, vt)
                else:
                    _skip_val(f, vt)

        self.arch = meta.get("general.architecture", "")
        self.name = meta.get("general.name", self.arch)
        self.bos_id = int(meta.get("tokenizer.ggml.bos_token_id", 200000))
        self.eos_id = int(meta.get("tokenizer.ggml.eos_token_id", 200001))
        self.eot_id = int(meta.get("tokenizer.ggml.eot_token_id", self.eos_id))
        self.add_bos = bool(meta.get("tokenizer.ggml.add_bos_token", True))
        self.chat_template = meta.get("tokenizer.chat_template", "")
        self.default_gen = {
            "temperature": float(meta.get("general.sampling.temp", 0.7)),
            "top_p": float(meta.get("general.sampling.top_p", 0.95)),
            "top_k": int(meta.get("general.sampling.top_k", 64)),
        }

        tokens = meta["tokenizer.ggml.tokens"]
        merges_raw = meta.get("tokenizer.ggml.merges", [])
        ttypes = meta.get("tokenizer.ggml.token_type", [])

        vocab = {tok: idx for idx, tok in enumerate(tokens)}
        merges = [tuple(m.split(" ", 1)) for m in merges_raw]

        inkling = meta.get("tokenizer.ggml.pre") == "inkling2"
        tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, byte_fallback=False, ignore_merges=inkling))
        tekken = meta.get("tokenizer.ggml.pre") == "tekken-num3"
        byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=not (inkling or tekken))
        if inkling or tekken:
            tok.pre_tokenizer = pre_tokenizers.Sequence([
                pre_tokenizers.Split(Regex(_TEKKEN_NUM3 if tekken else _INKLING2_SPLIT), behavior="isolated"), byte_level,
            ])
        else:
            tok.pre_tokenizer = byte_level
        tok.decoder = decoders.ByteLevel()

        # Register control/special tokens so `<|start|>`, `<|message|>`, `<|eot|>`, `<|eom|>` tokenize atomically
        specials = []
        for idx, t in enumerate(tokens):
            tt = ttypes[idx] if idx < len(ttypes) else 1
            if tt in (3, 4) or (t.startswith("<|") and t.endswith("|>")):
                specials.append(t)
        if specials:
            tok.add_special_tokens(specials)

        self._tok = tok
        self._tokens = tokens
        self._vocab = vocab
        self._special_ids = {vocab[s] for s in specials if s in vocab}
        self.start_id = vocab.get("<|start|>", -1)
        self.message_id = vocab.get("<|message|>", -1)
        self.eom_id = vocab.get("<|eom|>", -1)

        env = ImmutableSandboxedEnvironment(extensions=["jinja2.ext.do"])
        env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
        env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
        if self.arch == "nemochonk":
            env.globals.update(bos_token=tokens[self.bos_id], eos_token=tokens[self.eos_id])
        # Strip HuggingFace-only `{%- generation %}` / `{%- endgeneration %}` tags not in standard Jinja2
        tmpl_src = self.chat_template.replace("{%- generation %}", "").replace("{%- endgeneration %}", "")
        tmpl_src = tmpl_src.replace("{% generation %}", "").replace("{% endgeneration %}", "")
        self._tmpl = env.from_string(tmpl_src) if tmpl_src else None

    def encode(self, text: str, add_special_tokens: bool = True):
        ids = self._tok.encode(text, add_special_tokens=False).ids
        if add_special_tokens and self.add_bos and (not ids or ids[0] != self.bos_id):
            ids = [self.bos_id] + ids
        return ids

    def decode(self, ids, skip_special_tokens: bool = False):
        if skip_special_tokens:
            ids = [i for i in ids if i not in self._special_ids]
        return self._tok.decode(ids, skip_special_tokens=False)

    def render_chat(self, messages, tools=None, reasoning_effort="medium", add_generation_prompt=True):
        if self.arch == "nemochonk":
            for tool in tools or []:
                if (not isinstance(tool, dict) or tool.get("type") != "function"
                        or not isinstance(tool.get("function"), dict)
                        or not isinstance(tool["function"].get("name"), str)
                        or not tool["function"]["name"].strip()):
                    raise ValueError("Nano requires named function tools")
            effort = {"medium": "high", "xhigh": "max"}.get(reasoning_effort, reasoning_effort)
            return self._tmpl.render(messages=messages, tools=tools, reasoning_effort=effort,
                                     add_generation_prompt=add_generation_prompt)
        if reasoning_effort not in ("low", "medium", "high", "xhigh"):
            reasoning_effort = "low"
        # Glimmer's Jinja2 template requires tool_call.function.arguments to be a dict, not a JSON string
        norm_msgs = []
        for m in messages:
            m = dict(m)
            if m.get("tool_calls"):
                tcs = []
                for tc in m["tool_calls"]:
                    tc = dict(tc)
                    fn = dict(tc.get("function") or {})
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args) if args.strip() else {}
                        except Exception:
                            args = {}
                    if not isinstance(args, dict):
                        args = {}
                    fn["arguments"] = args
                    tc["function"] = fn
                    tcs.append(tc)
                m["tool_calls"] = tcs
            norm_msgs.append(m)
        if self._tmpl is None:
            out = ""
            for m in norm_msgs:
                out += f"<|start|>{m['role']}<|message|>{m.get('content', '')}<|eot|>"
            if add_generation_prompt:
                out += "<|start|>assistant"
            return out
        return self._tmpl.render(
            messages=norm_msgs,
            tools=tools or None,
            add_generation_prompt=add_generation_prompt,
            reasoning_effort=reasoning_effort,
        )

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=True, tokenize=True,
                            return_dict=True, reasoning_effort="medium", preserve_thinking=True, **kwargs):
        s = self.render_chat(messages, tools=tools, reasoning_effort=reasoning_effort,
                             add_generation_prompt=add_generation_prompt)
        if not tokenize:
            return s
        ids = self.encode(s, add_special_tokens=True)
        return {"input_ids": ids} if return_dict else ids
