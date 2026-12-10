"""Play Pawn (policy only, no search) against Stockfish at fixed UCI_Elo levels.

    uv run play.py weights/pawn-1m --levels 1600 1900 2200 --games 200 --avoid-repetition
"""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import chess
import chess.engine
import chess.pgn
import numpy as np
import torch

from pawn.engine import Engine
from pawn.model import count_params, load


def game_result(board, white):
    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        return "draw", outcome.termination.name.lower() if outcome else "move_cap"
    return ("win" if outcome.winner == white else "loss"), outcome.termination.name.lower()


def play_level(engine, level, games, movetime, open_plies, temp, seed, avoid_repetition,
               *, stockfish="stockfish", workers=8, max_plies=400, on_game=None, progress=False):
    """Keep one Stockfish per active game, recycling slots as games finish.

    Each game has its own opening RNG, so scheduling cannot change its samples.
    Stockfish's limited-strength randomness itself is not seedable through UCI.
    """
    if games < 1 or workers < 1 or max_plies < 1 or movetime <= 0:
        raise ValueError("games, workers, max_plies and movetime must be positive")
    boards = [chess.Board() for _ in range(games)]
    model_white = [i % 2 == 0 for i in range(games)]
    rngs = [np.random.default_rng(np.random.SeedSequence([seed, i])) for i in range(games)]
    limit = chess.engine.Limit(time=movetime)
    completed = 0
    last_progress = time.monotonic()
    with ExitStack() as stack:
        sfs = [stack.enter_context(chess.engine.SimpleEngine.popen_uci(stockfish))
               for _ in range(min(workers, games))]
        for sf in sfs:
            sf.configure({"UCI_LimitStrength": True, "UCI_Elo": level, "Threads": 1, "Hash": 16})
        slots = {slot: slot for slot in range(len(sfs))}
        next_game = len(slots)
        pool = stack.enter_context(ThreadPoolExecutor(len(sfs)))
        while slots:
            for slot, i in list(slots.items()):
                b = boards[i]
                if b.is_game_over(claim_draw=True) or b.ply() >= max_plies:
                    completed += 1
                    if on_game:
                        on_game(i, b, model_white[i])
                    if next_game < games:
                        slots[slot] = next_game
                        next_game += 1
                    else:
                        del slots[slot]
            if not slots:
                break
            mine = [i for i in slots.values() if boards[i].turn == model_white[i]]
            theirs = [(slot, i) for slot, i in slots.items() if boards[i].turn != model_white[i]]
            # Start CPU searches while CUDA chooses the model's moves.
            futures = [(i, pool.submit(sfs[slot].play, boards[i], limit, game=i)) for slot, i in theirs]
            opening = [i for i in mine if boards[i].ply() < open_plies]
            rest = [i for i in mine if boards[i].ply() >= open_plies]
            for i in opening:
                boards[i].push(engine.best_moves([boards[i]], temp, rngs[i], avoid_repetition)[0])
            for i, move in zip(rest, engine.best_moves([boards[i] for i in rest], 0.0, None, avoid_repetition)):
                boards[i].push(move)
            for i, future in futures:
                boards[i].push(future.result().move)
            if progress and time.monotonic() - last_progress >= 30:
                print(f"  SF {level}: {completed}/{games} games finished", flush=True)
                last_progress = time.monotonic()
    w = d = l = 0
    draws = Counter()
    for b, white in zip(boards, model_white):
        result, termination = game_result(b, white)
        if result == "draw":
            d += 1
            draws[termination] += 1
        elif result == "win":
            w += 1
        else:
            l += 1
    score = (w + 0.5 * d) / games
    return w, d, l, score, draws, list(zip(boards, model_white))


def mle_elo(results):
    """Maximum-likelihood rating given (opponent_elo, score, games) triples."""
    best, best_ll = None, -1e18
    for r in range(600, 3400):
        ll = 0.0
        for opp, s, n in results:
            p = 1 / (1 + 10 ** ((opp - r) / 400))
            ll += n * (s * math.log(p) + (1 - s) * math.log(1 - p))
        if ll > best_ll:
            best, best_ll = r, ll
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", nargs="+")
    ap.add_argument("--levels", type=int, nargs="+", default=[1320, 1600, 1900, 2200])
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--movetime", type=float, default=0.05)
    ap.add_argument("--open-plies", type=int, default=8, help="plies sampled with temperature for variety")
    ap.add_argument("--temp", type=float, default=0.5)
    ap.add_argument("--avoid-repetition", action="store_true")
    ap.add_argument("--stockfish", default="stockfish", help="Stockfish executable path")
    ap.add_argument("--workers", type=int, default=8, help="maximum simultaneous Stockfish processes")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--precision", choices=["float32", "bfloat16"], default="float32")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-plies", type=int, default=400)
    ap.add_argument("--output", type=Path, help="new results directory; includes JSON and PGN game records")
    args = ap.parse_args()
    if args.games < 1 or args.workers < 1 or args.max_plies < 1 or args.movetime <= 0 or args.seed < 0:
        ap.error("games, workers, max-plies and movetime must be positive; seed must be nonnegative")
    if len(set(Path(p).name for p in args.checkpoint)) != len(args.checkpoint):
        ap.error("checkpoint basenames must be unique")
    torch.set_num_threads(1)
    with chess.engine.SimpleEngine.popen_uci(args.stockfish) as sf:
        sf_id = sf.id
        elo_option = sf.options["UCI_Elo"]
        if any(not elo_option.min <= level <= elo_option.max for level in args.levels):
            ap.error(f"Stockfish supports UCI_Elo {elo_option.min}..{elo_option.max}")
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    all_results = []
    for checkpoint in args.checkpoint:
        model = load(checkpoint, device=args.device)
        model.compute_dtype = getattr(torch, args.precision)
        engine = Engine(model)
        print(f"\n{checkpoint}: {count_params(model):,} parameters, {next(model.parameters()).device}, {args.precision}", flush=True)
        report = {
            "checkpoint": checkpoint, "parameters": count_params(model),
            "weights_sha256": hashlib.sha256(Path(checkpoint + ".safetensors").read_bytes()).hexdigest(),
            "config": json.loads(Path(checkpoint + ".json").read_text()),
            "stockfish": sf_id, "started_utc": datetime.now(timezone.utc).isoformat(),
            "stockfish_sha256": hashlib.sha256(Path(shutil.which(args.stockfish) or args.stockfish).read_bytes()).hexdigest(),
            "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "settings": {**vars(args), "output": str(args.output), "threads": 1, "hash_mb": 16,
                         "device_resolved": str(next(model.parameters()).device), "torch": torch.__version__,
                         "gpu": torch.cuda.get_device_name() if next(model.parameters()).is_cuda else None},
            "levels": [], "complete": False,
        }
        started = time.monotonic()
        results = []
        with ExitStack() as stack:
            if args.output:
                folder = args.output / Path(checkpoint).name
                folder.mkdir()
                records = stack.enter_context((folder / "games.jsonl").open("w", encoding="utf-8"))
                pgn = stack.enter_context((folder / "games.pgn").open("w", encoding="utf-8"))

            def save_report():
                report["elapsed_seconds"] = time.monotonic() - started
                if args.output:
                    temporary = folder / "summary.tmp"
                    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                    temporary.replace(folder / "summary.json")

            save_report()
            for k, level in enumerate(args.levels):
                def on_game(i, board, white):
                    if not args.output:
                        return
                    result, termination = game_result(board, white)
                    record = {"level": level, "game": i, "model_white": white, "result": result,
                              "termination": termination, "plies": board.ply(), "final_fen": board.fen(),
                              "moves": [m.uci() for m in board.move_stack]}
                    records.write(json.dumps(record) + "\n")
                    records.flush()
                    game = chess.pgn.Game.from_board(board)
                    game.headers.update({"Event": "Pawn CUDA vs Stockfish", "Site": "Local",
                                         "Date": datetime.now().strftime("%Y.%m.%d"), "Round": str(i + 1),
                                         "White": Path(checkpoint).name if white else f"Stockfish {level}",
                                         "Black": f"Stockfish {level}" if white else Path(checkpoint).name,
                                         "Result": board.result(claim_draw=True) if termination != "move_cap" else "1/2-1/2",
                                         "Termination": termination, "StockfishElo": str(level)})
                    pgn.write(str(game) + "\n\n")
                    pgn.flush()

                w, d, l, s, draws, _ = play_level(
                    engine, level, args.games, args.movetime, args.open_plies, args.temp, args.seed + k,
                    args.avoid_repetition, stockfish=args.stockfish, workers=args.workers,
                    max_plies=args.max_plies, on_game=on_game, progress=True,
                )
                perf = level + 400 * math.log10(max(s, 1e-3) / max(1 - s, 1e-3))
                print(f"vs SF {level}: +{w} ={d} -{l}  score {s:.3f}  perf {perf:.0f}  draws {dict(draws)}", flush=True)
                results.append((level, s, args.games))
                report["levels"].append({"elo": level, "wins": w, "draws": d, "losses": l,
                                         "score": s, "performance_elo": perf, "draw_reasons": dict(draws)})
                report["estimated_stockfish_elo"] = mle_elo(results)
                save_report()
            report["complete"] = True
            save_report()
        print(f"estimated Elo (Stockfish UCI_Elo scale): {mle_elo(results)}", flush=True)
        all_results.append(report)
        if args.output:
            (args.output / "comparison.json").write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")
        del engine, model


if __name__ == "__main__":
    main()
