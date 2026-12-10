# CUDA 90M model matches against Stockfish 19

Completed 2026-12-10. Each checkpoint was trained on 90 million positions. Each model played 600 games: 200 at each Stockfish UCI_Elo setting (1600, 1900, 2200), with 100 games as White and 100 as Black per setting. The separate four-game pilot is excluded.

## Overall results

| Model | Parameters | Wins | Draws | Losses | Score | Stockfish-scale estimate | Approx. 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| 366K | 366,036 | 245 | 173 | 182 | 55.25% | 1954 | 1921–1987 |
| 704K | 703,636 | 285 | 169 | 146 | 61.58% | 2020 | 1987–2054 |
| 876K | 876,250 | 295 | 176 | 129 | 63.83% | 2045 | 2012–2078 |
| 942K | 942,057 | 328 | 148 | 124 | 67.00% | 2079 | 2045–2114 |

Score counts a win as 1, a draw as 0.5 and a loss as 0. Intervals use 20,000 bootstrap resamples stratified by opponent level, assuming independent games. They capture game-sampling variability, not uncertainty from training seeds, repeated openings, hardware or the strength calibration of Stockfish.

The 942K model was added after the initial three-model comparison. Its engine and runner
hashes, match settings, GPU and PyTorch version match those of all three prior runs;
see [protocol verification](protocol_verification.json). The prior game records are retained.

942K has the highest observed score at every opponent setting. Its overall lead over 876K is
3.17 percentage points (34 estimated rating points), but the approximate 95% interval includes
zero, so these games do not establish that it is stronger. Its observed leads over the smaller
models are larger. The 704K model uses 25.3% fewer parameters than 942K, with a 5.42-point lower
percentage score in this benchmark.

| 942K compared with | Score difference | Estimated rating difference | Approx. 95% interval for rating difference |
|---|---:|---:|---:|
| 366K | +11.75 percentage points | +125 | +78 to +173 |
| 704K | +5.42 percentage points | +59 | +12 to +107 |
| 876K | +3.17 percentage points | +34 | -13 to +82 |

These are exploratory, unadjusted pairwise intervals under the same game-independence
assumption. Full results for all six pairs are in [pairwise uncertainty](pairwise_uncertainty.json).

## Results by opponent

| Model | Stockfish setting | Wins | Draws | Losses | Score |
|---|---:|---:|---:|---:|---:|
| 366K | 1600 | 124 | 38 | 38 | 71.50% |
| 366K | 1900 | 77 | 57 | 66 | 52.75% |
| 366K | 2200 | 44 | 78 | 78 | 41.50% |
| 704K | 1600 | 129 | 41 | 30 | 74.75% |
| 704K | 1900 | 93 | 61 | 46 | 61.75% |
| 704K | 2200 | 63 | 67 | 70 | 48.25% |
| 876K | 1600 | 140 | 35 | 25 | 78.75% |
| 876K | 1900 | 100 | 52 | 48 | 63.00% |
| 876K | 2200 | 55 | 89 | 56 | 49.75% |
| 942K | 1600 | 141 | 36 | 23 | 79.50% |
| 942K | 1900 | 113 | 47 | 40 | 68.25% |
| 942K | 2200 | 74 | 65 | 61 | 53.25% |

## Protocol and limits

- Official [Stockfish 19 Windows universal binary](https://stockfishchess.org/download/), `UCI_LimitStrength=true`, 50 ms per move, one thread and 16 MB hash per engine.
- At most eight games run concurrently. Each active game retains its own Stockfish process; reusing a process for another game sends the UCI new-game reset.
- Pawn uses CUDA on an RTX 3070 Ti, float32 inference, legal-move masking and no search. Its opening moves are sampled at temperature 0.5 while board ply is below 8; later moves are greedy. The value-dependent repetition filter is enabled.
- Colours alternate. Claimable draws are accepted and games are capped at 400 plies. Each level uses seed 0, 1 or 2; each game has an independent opening RNG derived from the level seed and game number. Openings can differ between models.
- Stockfish has no UCI seed option for its limited-strength randomness. Timed searches and reruns therefore need not produce identical games.
- These are limited-strength benchmark ratings, not FIDE or Lichess ratings, and do not imply performance against unrestricted Stockfish. Repetition draws are frequent; earlier project analysis found that weak Stockfish settings sometimes repeat instead of converting winning positions. See [the original caveat](../matches.md).
- The original project benchmark used the same nominal game settings, but different hardware and opening RNG scheduling. Treat comparisons with those historical ratings cautiously.

## Verification and files

All 2,400 games were independently replayed: every move was legal, all outcomes and final FENs matched, PGNs agreed with JSON records, colour counts were balanced, and summaries reconciled. Checkpoint hashes remained unchanged. The three match-runner unit tests also passed.

[Combined metadata and results](comparison.json) · [Verification and uncertainty](audit.json)

| Model | Checkpoint prefix | Summary | Games | Runtime |
|---|---|---|---|---:|
| 366K | `checkpoints/ablations_cuda_90m/combo_shared4` | [JSON](combo_shared4/summary.json) | [PGN](combo_shared4/games.pgn), [JSONL](combo_shared4/games.jsonl) | 7.55 min |
| 704K | `checkpoints/ablations_cuda_90m/combo` | [JSON](combo/summary.json) | [PGN](combo/games.pgn), [JSONL](combo/games.jsonl) | 7.61 min |
| 876K | `checkpoints/ablations_cuda_90m/relative` | [JSON](relative/summary.json) | [PGN](relative/games.pgn), [JSONL](relative/games.jsonl) | 7.60 min |
| 942K | `checkpoints/pawn1m_90m` | [JSON](pawn1m_90m/summary.json) | [PGN](pawn1m_90m/games.pgn), [JSONL](pawn1m_90m/games.jsonl) | 7.46 min |

## Rerun

Choose a new output directory; the runner refuses to overwrite an existing one.

```powershell
.venv\Scripts\python.exe play.py checkpoints/ablations_cuda_90m/combo_shared4 checkpoints/ablations_cuda_90m/combo checkpoints/ablations_cuda_90m/relative checkpoints/pawn1m_90m --stockfish data/stockfish/sf19/stockfish/stockfish-windows-x86-64-universal.exe --device cuda --levels 1600 1900 2200 --games 200 --workers 8 --avoid-repetition --output results/matches_rerun
```
