# Pawn

A **0.94M-parameter** chess transformer that plays without search: one forward pass per move,
no tree search, no lookahead. It solves **74.6%** of DeepMind's 10,000-puzzle benchmark, where
DeepMind's 9M-parameter searchless model solves 85.5%, and plays at roughly 2000-level strength.

**[Play against Pawn in your browser](https://d3xvn.com/pawn)**. The model runs locally on your device.

**[Read how it was built](https://medium.com/@d3xvn/how-i-trained-pawn-the-strongest-transformer-based-searchless-chess-model-below-1m-parameters-67c5a58b31e8)**, a technical write-up on Medium.

The original model was trained from scratch on a single MacBook (M4 Pro) in about 10 hours, using Stockfish
evaluations from the public [Lichess evaluation database](https://database.lichess.org/#evals).

This checkout uses **PyTorch** for training and inference on **NVIDIA CUDA or CPU**.
It loads the original MLX `.safetensors` weights directly. The results below describe the
original MLX run; results of the 90M-position CUDA runs are under [Variants](#variants).

![Pawn checkmating Stockfish 19 at its 2500 Elo setting](assets/pawn-vs-stockfish.gif)

*One of Pawn's wins against Stockfish 19 at its limited-strength 2500 Elo setting.*

## Results

| Metric | Pawn (0.94M) |
|---|---|
| DeepMind puzzle set (10,000 Lichess puzzles, exact-sequence match) | **74.6%** |
| Matches Stockfish's best move on held-out positions | 53.9% |
| Elo vs Stockfish 19 at fixed strength (600 games, see caveats) | ~2109 |

Puzzle accuracy by puzzle rating:

| Rating | 400–799 | 800–1199 | 1200–1599 | 1600–1999 | 2000–2399 | 2400–2799 |
|---|---|---|---|---|---|---|
| Solved | 98.1% | 94.1% | 84.5% | 64.6% | 37.0% | 12.7% |

Puzzle scoring follows DeepMind's protocol exactly: the model must reproduce the full solution
line, except that any checkmating move also counts. Every position from the puzzle set was
removed from the training data. Match details and raw training logs are in [`results/`](results).

### How it compares

Only the DeepMind puzzle comparison is like-for-like. The other projects measure strength in
different ways, so treat the rest as rough placement.

| Model | Params | Reported result | Comparable? |
|---|---|---|---|
| **Pawn** | **0.94M** | 74.6% DeepMind puzzles; ~2109 vs fixed-strength Stockfish | — |
| [DeepMind searchless chess](https://arxiv.org/abs/2402.04494) | 9M | 85.5% DeepMind puzzles; 2054 Lichess blitz (mostly vs bots) | Puzzles: yes |
| [searchless-chess ViT-Small](https://github.com/mateuszgrzyb-pl/searchless-chess) | 2.64M | ~1817 estimated from puzzles | Same method, different puzzles |
| [searchless-chess ViT-Medium](https://github.com/mateuszgrzyb-pl/searchless-chess) | 9.5M | ~1960 estimated from puzzles | Same method, different puzzles |
| [chess-lm XS](https://huggingface.co/sinha/chess-lm) (move-list LLM) | 5.2M | ~1182 vs fixed-strength Stockfish | Similar scale, different settings |
| [Chessformer GAB-2.5M](https://arxiv.org/abs/2605.19091) | 2.5M | 61.5% puzzles | Different puzzle set |

Using the same "puzzle rating solved half the time" estimate as searchless-chess, Pawn lands
at roughly 1880–1960. We are not aware of a published searchless model under 1M parameters
that reports stronger results, but small Leela Chess Zero networks and Maia-1 have not yet been
measured under the same settings.

### Caveats

- **The Stockfish Elo is inflated.** Most draws are threefold repetitions in positions where
  *the model is losing* and limited-strength Stockfish fails to convert. The analysis is in
  [`results/matches.md`](results/matches.md). The number is useful for comparing our own models,
  not as a human rating.
- **No game history.** The model sees only the current position, so it can't detect
  repetitions or the fifty-move rule. An optional filter (`--avoid-repetition`) skips moves that
  repeat a position whenever the value head thinks it's winning.
- **Pawns always promote to a queen.** The move head scores from-square/to-square pairs, so
  under-promotions share a slot with queen promotion.

## Architecture

An encoder-only transformer over the 64 squares, always seen from the side to move.

- **Input:** one token per square (13 piece types, board mirrored when Black is to move),
  plus learned castling-rights and en-passant embeddings added to every token.
- **Body:** 8 pre-norm blocks, width 96, 4 heads, QK-norm, SwiGLU MLP.
- **Geometric Attention Bias (GAB)** from [Chessformer](https://arxiv.org/abs/2605.19091):
  each layer compresses the board into a small vector and uses it to mix a bank of 16 learned
  64×64 attention-bias templates, so attention can follow chess geometry (diagonals, knight
  jumps) that changes with the position. The template bank is shared across layers to fit the
  parameter budget.
- **Move head:** a bilinear from-square/to-square score, giving 4096 logits for about 6K
  parameters. Illegal moves are masked at inference.
- **Value head:** predicts the side to move's win probability. It's trained as an auxiliary
  loss and used only by the repetition filter.

### Variants

`train.py` has options for smaller versions of the model. Each configuration below was trained
on 90M positions on CUDA. Elo is on Stockfish's limited-strength scale, from 600 games per model;

| Config | Params | Puzzles | 1600–1999 | 2000–2399 | Best-move accuracy | Val policy loss | Elo vs Stockfish | Positions/s |
|---|---|---|---|---|---|---|---|---|
| Final architecture | 942K | 73.4% | 61.6% | 35.3% | 53.3% | 1.525 | 2079 | 27.5K |
| `--gab-relative` | 876K | 73.1% | 61.2% | 36.2% | 53.0% | 1.532 | 2045 | 22.2K |
| Combo | 704K | 72.0% | 60.0% | 33.5% | 52.4% | 1.551 | 2020 | 23.8K |
| Width 80 (size control) | 714K | 71.5% | 59.0% | 32.3% | 52.5% | 1.549 | — | 16.0K |
| Combo + `--unique-layers 4` | 366K | 67.6% | 53.6% | 28.1% | 50.4% | 1.616 | 1954 | 24.2K |
| Width 48 (size control) | 380K | 65.2% | 47.7% | 24.2% | 49.6% | 1.641 | — | 19.1K |

Relative templates stay within noise of the original bank (−0.4 puzzle points, +0.007 loss)
at 7% fewer parameters, but train 19% slower. The 704K combo loses 1.4 puzzle points and ties
width 80 on loss while edging it on puzzles. At under 400K parameters, sharing blocks still
leads a plain narrow model by 2.5 puzzle points and 0.025 loss. Widths 80 and 48 train slower
than width 96 despite being smaller, probably because their 20- and 12-wide attention heads
fit the GPU's kernels poorly.

Combo is `--gab-relative --mlp-mult 1.3333333333333333 --value-dim 2`. The best
validation-policy checkpoint of each variant is in `weights/`: `relative_best`, `combo_best`,
`combo_shared4_best`, `dim80_best` and `dim48_best`. Training logs of the variants are in
[`results/ablations/cuda_90m`](results/ablations/cuda_90m).

- `--gab-relative` replaces the 64×64 GAB templates with 225 templates indexed by the rank and
  file offset between two squares.
- `--unique-layers 4` cycles 4 shared blocks through the 8 layers.
- `--mlp-mult` sets the MLP width and `--value-dim` the value head's channels per square.

## Original training recipe

- **Data:** the first 180M positions of the Lichess evaluation database, which stores
  Stockfish's top lines (up to 5) for each position. The move target is a soft distribution over
  those lines, weighted by win probability with temperature 0.02. The value target is the best
  line's win probability.
- **Optimizers:** [Muon](https://kellerjordan.github.io/posts/muon/) (lr 0.02) for the
  transformer's weight matrices; AdamW (lr 3e-3) for embeddings, norms and heads.
- **Schedule:** batch size 1024, one pass over the data, 500 warmup steps, constant learning
  rate, then linear decay over the final 25%. Loss = move cross-entropy + 0.5 × value loss.
- **Precision:** transformer blocks in bfloat16, embeddings and heads in float32. Move logits
  grow past 100, where bfloat16 can only represent whole numbers, so running the heads in
  bfloat16 quietly ruins training. The failed run is in
  [`results/train_60m_bf16_failed.jsonl`](results/train_60m_bf16_failed.jsonl).
- **Hardware:** a MacBook Pro (M4 Pro, 48GB) with [MLX](https://github.com/ml-explore/mlx),
  at about 5,000 positions per second, about 10 hours in total.

Going from 60M to 180M positions raised puzzle accuracy from 71.9% to 74.6% and gained about
36 Elo against Stockfish. Validation loss was still falling at the end of the run.

## Usage

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/), and an NVIDIA driver for CUDA.
Install the CUDA build on Windows or Linux:

```powershell
uv sync --extra cuda
uv run --extra cuda python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

The `cuda` extra selects PyTorch's CUDA 12.8 wheel index, following the
[PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/).
Keep `--extra cuda` on subsequent `uv run` commands so uv keeps that build installed.
For CPU use, run `uv sync`, omit `--extra cuda`, and pass `--device cpu` to training.
Inference selects CUDA automatically when available; the Python API also accepts
`load("weights/pawn-1m", device="cpu")` or `device="cuda:0"`.
Matches require `stockfish` on PATH; preparing the compressed database requires `zstd`.

**Play in the browser:**

```bash
uv run --extra cuda demo.py            # http://localhost:8000
```

**Score puzzles:**

```bash
curl -L -o data/puzzles.csv https://storage.googleapis.com/searchless_chess/data/puzzles.csv
uv run --extra cuda python -c "from pawn.engine import Engine, puzzle_accuracy; from pawn.model import load; print(puzzle_accuracy(Engine(load('weights/pawn-1m'))))"
```

**Play matches against Stockfish:**

```bash
uv run --extra cuda play.py weights/pawn-1m --levels 1600 1900 2200 --games 200 --avoid-repetition
```

Use `--stockfish PATH_TO_EXE` when Stockfish is not on `PATH`. Matches use at most
`--workers 8` Stockfish processes (one thread and 16 MB hash each), with CUDA inference
when available. `--device cuda` requires CUDA; inference defaults to float32.

Pass several checkpoint prefixes to compare models under the same settings. For example:

```powershell
uv run --extra cuda play.py weights/combo_shared4_best weights/combo_best weights/relative_best --device cuda --levels 1600 1900 2200 --games 200 --avoid-repetition --output results/matches_comparison
```

`--output` must name a new directory. Each model gets a `summary.json`, plus `games.jsonl`
and `games.pgn` flushed after every completed game. The summary records checkpoint and
engine hashes, precision, hardware and match settings; `comparison.json` collects completed
models. Opening sampling uses a separate seeded RNG per game. Stockfish's limited-strength
randomness and timed searches are not exactly reproducible. Ratings are on Stockfish's
limited-strength scale, with the draw-related caveats in [the match report](results/matches.md).

**Download and prepare training data (Windows or Linux):**

```powershell
uv run --extra cuda --extra data download_data.py --positions 180000000
```

This downloads the puzzle file if needed, streams the public Lichess evaluations through
Zstandard, and saves training shards under `data/evals`. It excludes the puzzle positions
and holds out approximately 100K validation positions. No raw database copy or external
`zstd` executable is needed. The full prepared dataset occupies approximately 16 GB.

Progress and source metadata are saved in `data/evals/progress.json` and
`data/evals/download.json`. If interrupted, rerun the same command: it replays the source
up to the last saved shard, then continues. It checks that the source version and puzzle
file have not changed. `--workers 6` limits CPU concurrency; `--positions 2000000 --out
data/evals_small` prepares a smaller separate dataset.

**Alternative preparation with external zstd (Bash / Linux):**

```bash
mkdir -p data
curl -L -o data/puzzles.csv https://storage.googleapis.com/searchless_chess/data/puzzles.csv
curl -s https://database.lichess.org/lichess_db_eval.jsonl.zst | zstd -dc | uv run --extra cuda prep.py
```

`prep.py` drops every position from the puzzle set before writing training data, and holds out
the first ~120K positions of the dump as a validation set.

On Windows, install `zstd` and use this PowerShell sequence. The streaming command runs
inside `cmd` to preserve the compressed bytes through the pipe:

```powershell
New-Item -ItemType Directory -Force data
curl.exe -L -o data/puzzles.csv https://storage.googleapis.com/searchless_chess/data/puzzles.csv
cmd /c "curl.exe -L https://database.lichess.org/lichess_db_eval.jsonl.zst | zstd -dc | .venv\Scripts\python.exe prep.py"
```

The default preparation is large (180M positions, approximately 15 GB of shards).
For an initial experiment, append `--max 2000000` to `prep.py`.

**Pack a shuffled training sample:**

```powershell
uv run --extra cuda pack_data.py --source data/evals --out data/evals_90m --positions 90000000
```

This draws a uniform 90M-position sample from the prepared shards, shuffles it globally with
bounded RAM, and writes fixed-size 88-byte records to `data/evals_90m/train.bin` (about 7.4 GB)
next to a copy of `val.npz`. Training then reads 262,144-record blocks sequentially, shuffles
each block in RAM, and shuffles block order in later epochs. Random reads from the original
shards are no longer on the critical path. `train.py --data data/evals` still accepts unpacked
NPZ shards through the slower random-access loader.

**Train on CUDA (Windows or Linux):**

```powershell
uv sync --extra cuda --extra compile
uv run --extra cuda --extra compile train.py --name pawn1m_90m
```

The defaults train on `data/evals_90m` for 90M positions with batch 1024 in a single
micro-batch. On an RTX 3070 Ti this runs at about 27,700 positions per second, or about
0.9 hours plus validation. The first compilation takes about 80 seconds; Inductor caches
it, so later runs start in seconds.

- `--execution auto` uses `torch.compile` (Inductor/Triton) when Triton is installed and
  CUDA graphs otherwise. `eager`, `cuda-graphs`, `compile` and `compile-graphs` select a
  path explicitly. Measurements are in [`results/speed.jsonl`](results/speed.jsonl):

  | Execution | Micro-batch | Positions/s | 90M positions |
  |---|---|---|---|
  | `eager` | 1024 | 14,200 | 1.8 h |
  | `cuda-graphs` | 1024 | 14,600 | 1.7 h |
  | `compile` | 512 | 16,400 | 1.5 h |
  | `compile-graphs` | 512 | 26,500 | 0.9 h |
  | `compile` (default) | 1024 | 27,700 | 0.9 h |
  | `compile-graphs` | 1024 | 27,100 | 0.9 h |

  Medians of up to seven runs on a desktop GPU shared with other applications; single runs
  varied by up to 40%. Compilation fuses RMSNorm, residual and activation kernels, which took
  about a third of each eager step (the 24-wide QK norms run 262K tiny rows per call). At
  micro-batch 1024 the compiled step is GPU-bound and CUDA graphs on top add nothing
  measurable; at 512 they remove the launch overhead that otherwise dominates.
- `--batch` is the effective batch per optimizer update. `--micro-batch` splits it into
  accumulated forward/backward passes; use 512 or 256 if GPU memory is tight. Keep
  `--batch` a multiple of `--micro-batch`: a smaller remainder runs eagerly.
- `--precision auto` uses BF16 autocast for the transformer body on supported GPUs.
  Embeddings, final normalization, policy/value heads, master parameters, gradient
  accumulation and optimizer state stay FP32, in every execution mode.
- Muon updates the transformer matrices; `--optimizer batched` (default) stacks equal-shaped
  matrices from all layers into batched Newton-Schulz GEMMs, with `torch.optim.Muon`'s
  numerics. AdamW (fused) updates the other parameters. PyTorch kernels and optimizer
  numerics differ from MLX, so this is not a bit-for-bit reproduction of the original run.
- One host thread prepares and pins up to `--prefetch` batches while the GPU trains; each
  batch is copied on a separate CUDA stream so the transfer overlaps the previous update.
- Nonfinite gradients are flagged on the GPU instead of synchronizing every update. The flag
  is checked at each log, validation and save, so training stops before any checkpoint is
  written from affected weights.
- `--positions` counts samples seen, repeating shuffled epochs when needed. The final
  partial batch is included. `--seed` controls initialization and sample order.
- Validation writes `<name>.safetensors`, `<name>.json`, and the best validation-policy
  checkpoint `<name>_best.*` under `checkpoints/`. Logs are `<name>.log.jsonl`.
- `<name>.last.pt` holds the model, optimizer state, RNG state and data position, saved every
  `--save-every` updates and at each validation. Ctrl+C saves after the current update.
  Continue with `--resume checkpoints/<name>.last.pt`; it refuses a different dataset or
  training recipe.
- Puzzle evaluation uses `data/puzzles.csv` when present. Use `--skip-puzzles` to
  disable it or `--puzzles PATH` to select another file. Missing puzzles do not block training.

Measure throughput without touching checkpoints:

```powershell
uv run --extra cuda --extra compile benchmark.py --execution compile --micro-batch 1024
```

A short check using prepared data:

```powershell
uv run --extra cuda --extra compile train.py --name cuda_check --positions 4096 --log-every 1 --skip-puzzles
uv run --extra cuda demo.py checkpoints/cuda_check
```

## Repository layout

| Path | Contents |
|---|---|
| `pawn/board.py` | Board encoding, move indexing, centipawn-to-win-probability conversion |
| `pawn/model.py` | The model, plus saving and loading |
| `pawn/engine.py` | Batched move selection with legal-move masking; puzzle scoring |
| `pawn/data.py` | Memory-mapped training and validation shard loading |
| `pawn/packed.py`, `pack_data.py` | Globally shuffled fixed-record sample with sequential block reads |
| `pawn/input.py` | Host prefetch thread and asynchronous CUDA transfers |
| `pawn/training.py` | Execution modes, gradient accumulation, batched Muon |
| `download_data.py` | Streaming download and preparation with bounded memory and resume |
| `prep.py` | Streams the Lichess dump into training shards |
| `train.py` | Training loop with validation, puzzle checkpoints and resume |
| `benchmark.py` | End-to-end training throughput measurement |
| `play.py` | Matches against Stockfish with Elo estimation |
| `demo.py`, `pawn/demo.html` | Browser demo |
| `weights/` | Original model (`pawn-1m`) and the variant checkpoints |
| `results/` | Training logs, speed measurements and match results |

## Acknowledgements

Built on ideas from [Grandmaster-Level Chess Without Search](https://arxiv.org/abs/2402.04494)
(Ruoss et al.), whose puzzle set we use for evaluation, and
[Chessformer](https://arxiv.org/abs/2605.19091) (Leela Chess Zero / Maia), whose Geometric
Attention Bias the model uses. Training data comes from the Lichess evaluation database (CC0).

## License

MIT
