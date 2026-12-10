# Ataxx Game-Playing AI Agent

An AI agent for **Ataxx**, a two-player strategy game on boards from 6×6 to 12×12, built for McGill's COMP 424
(Artificial Intelligence) tournament. Every move must be chosen in under **2 seconds**.

My team's agent is in [`agents/student_agent.py`](agents/student_agent.py). The game engine, simulator and
baseline agents come from the course (see [Credits](#credits)).

## The game in one paragraph

Each turn a player either **clones** a piece to an adjacent square (distance 1) or **jumps** a piece up to two
squares away. Every opponent piece next to the landing square flips to your colour. The game ends when the board
fills or a player cannot move; whoever has more pieces wins. Some boards have obstacles that block movement.

## How the agent decides

```
iterative deepening (depth 1, 2, 3 … until 1.8 s)
└── minimax with alpha-beta pruning
    ├── transposition table   (board bytes → depth, score, bound, best move)
    ├── move ordering         (previous best move → corners → captures → clones → jumps)
    └── evaluation at the leaves
        ├── piece difference          × 10
        ├── corners held              ± 30
        └── frontier mobility         × 10
```

| Technique | Why it helps |
|---|---|
| **Iterative deepening** | Always has a complete answer ready when time runs out; searches deeper on easy positions |
| **Alpha-beta pruning** | Skips branches that cannot change the decision |
| **Transposition table** | The same position is often reached by different move orders; cached scores and best moves avoid re-searching it |
| **Move ordering** | Trying the strongest moves first makes alpha-beta prune far more |
| **Frontier mobility** | On obstacle boards a player that gets boxed in loses even with more pieces, so the agent counts the empty squares each side can still reach. It is computed with vectorised NumPy slicing (about 100× faster than listing all legal moves) |

## Run it

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# one game against the course's greedy baseline, with a display
python simulator.py --player_1 student_agent --player_2 greedy_corners_agent --display

# many games on random boards from boards/
python simulator.py --player_1 student_agent --player_2 greedy_corners_agent --autoplay --autoplay_runs 20

# play against it yourself
python simulator.py --player_1 human_agent --player_2 student_agent --display
```

## What I learned

Early versions won inconsistently against the course's benchmark agent. We fixed it by studying the benchmark
and tuning our heuristics around particular starting boards (such as `watch_the_sides` and `point4`), which
stabilised the win rate on those boards but is a form of overfitting: in a real game the agent can't know the board or the opponent in advance. If I rebuilt it,
I would invest earlier in a general evaluation function (the frontier-mobility term above is a step in that
direction) and test on boards the agent has never seen, with many games per setting, to tell real improvement
from luck.

## Repository structure

```
├── agents/
│   ├── student_agent.py          ← our agent
│   ├── greedy_corners_agent.py   course baseline
│   ├── random_agent.py           course baseline
│   └── human_agent.py            play from the keyboard
├── boards/                       starting boards used for testing
├── simulator.py, world.py, helpers.py, ui.py …   course game engine
└── LICENSE                       MIT licence of the course framework
```

## Credits

Final project for COMP 424 (Artificial Intelligence), McGill University, Fall 2025, built as a team of three.
The game framework (simulator, world, helpers, UI and baseline agents) is © 2024 David Meger, Golnoosh Farnadi,
Nima Fathi, Sebastian Sabry and Jack Wei, from the course repository
[davaus80/COMP424-Fall2025](https://github.com/davaus80/COMP424-Fall2025), used under the MIT licence included
here. The agent in `agents/student_agent.py` is our own work.

Author: Zijia Zhang · [LinkedIn](https://www.linkedin.com/in/zijia-zhang04/) · [Portfolio](https://zhangaiyou07.github.io)
