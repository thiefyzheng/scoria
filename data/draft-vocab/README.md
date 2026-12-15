# MTP draft vocabulary

`qwen4-mtp.txt` is from [Basalt](https://github.com/jesdga95/basalt) (`data/draft-vocab/qwen4-mtp.txt`, MIT,
Copyright (c) 2026 Jesús Gulfo; the license is in `LICENSE.basalt`). It lists the token ids the MTP draft head
scores. With it the head's output matrix covers 106K of the 248K tokens, which is what lets `--profile iq5` with
`--mtp` fit in 24 GiB. `tools/serve.py` passes it to the engine whenever MTP is on and `--draft-vocab` is not
given; drafts are verified by the main model, so the vocabulary changes speed, never the output.
