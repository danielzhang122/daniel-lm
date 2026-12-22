# daniellm

i went down an ai rabbit hole and now i'm a little scared they're gonna take over the world. so i'm building one from scratch (somewhat). hopefully it'll be my in with the machines if things get weird.

in case the world actually ends, i'd like a quick little everything guide on hand, and preferably one that doesn't ask me to renew a subscription. i know i could just host a pre-trained llm locally, but wheres the fun in that? instead, i made a useless model that kinda just spits out nonsense. so much for survival of the fittest.

**the goal:** an offline companion trained on my own hardware (RTX 4070 Ti, 12 GB) that can hold simple conversations and search a local reference library. "from scratch" means random weight initialization; tokenizer training (`tokenizers`), dataset loading (`datasets`), and autograd (PyTorch) are library code. i want to rewrite backprop myself eventually as an exercise; right now i'm literally using an llm to learn about llms so i can make an llm.

i also threw together a quick web dashboard to watch training live. finally putting my $3K gaming pc to use on something other than roblox.

tokenizers, transformers, neural networks, yada yada yada

## models & status

GPT-style decoder, 16,384-token byte-level BPE vocab, tied input/output embeddings. Trained on English Wikipedia (`wikimedia/wikipedia`, `20231101.en`, ~4.5B tokens) with AdamW (wd 0.1, lr 3e-4 → 3e-5, 2k warmup, bf16):

| | `runs/full` | `runs/big` |
|---|---|---|
| params | 34M | 98M (98,388,480) |
| layers / width / heads | 8 / 512 / 8 | 12 / 768 / 12 |
| context | 512 | 1,024 |
| throughput (4070 Ti) | ~155k tok/s | ~60k tok/s |
| status | done (1 pass); repeats itself and hallucinates | training (275k steps × 16,384 tok ≈ 21h) |

next up: second stage on [fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (3B tokens), then dialogue training. offline library and portable export aren't finished yet.

## install (windows, python 3.13, nvidia gpu)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

## quick start

```powershell
python prepare.py --articles 10000
python train.py --steps 100
python train.py --steps 100 --width 768 --layers 12 --heads 12 --context 1024 --out runs/bigger
python generate.py --prompt 'The Solar System'
python dashboard.py                        # http://127.0.0.1:8765
```

(`python` = `.\.venv\Scripts\python.exe`.) full pipeline reference: [docs/usage.md](docs/usage.md).
