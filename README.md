<div align="center">

<p>
<picture>
  <source media="(prefers-color-scheme:dark)" srcset="assets/readme/wordmark-dark.svg">
  <img src="assets/readme/wordmark-light.svg" width="480" alt="Chinese Checkers">
</picture>
</p>

**A reinforcement learning agent for Chinese Checkers with two to six players.<br>It came second of 24 teams in the course tournament at the University of Agder in May 2026.**

[Result](#tournament-result) · [How it plays](#how-it-plays) · [How it was trained](#how-it-was-trained) · [An idea that did not hold](#an-idea-that-did-not-hold) · [Run it](#run-it)

<p>
<picture>
  <source media="(prefers-reduced-motion:reduce) and (prefers-color-scheme:dark)" srcset="assets/readme/replay-still-dark.svg">
  <source media="(prefers-reduced-motion:reduce)" srcset="assets/readme/replay-still-light.svg">
  <source media="(prefers-color-scheme:dark)" srcset="assets/readme/replay-dark.svg">
  <img src="assets/readme/replay-light.svg" width="520" alt="A six-player tournament game replayed on a star-shaped board. The agent plays yellow and brings all ten pins home.">
</picture>
</p>

<sub>Round 4, game 2 of the tournament, replayed from the [server log](tournament%2022%20Mai/games_round_4/game_616b4fbd-0012-43da-8a10-33e3d1f2ed31.log). The agent plays yellow. Six players, 283 moves.</sub>

</div>

## What it is

Each player starts with ten pins in one point of a star and races them to the opposite point, by single steps or by chains of jumps over other pins. Nothing is ever captured, so other players' pins are both obstacles and ladders.

This repository holds the agent, its training code, the earlier attempts, and the full logs of the tournament. It was built for the course IKT460 Reinforcement Learning. The game engine, the server and the rules come from the course and were written by Rupsa Saha. Their original instructions are in [GAME.md](GAME.md).

## Tournament result

<p>
<picture>
  <source media="(max-width:640px) and (prefers-color-scheme:dark)" srcset="assets/readme/standings-phone-dark.svg">
  <source media="(max-width:640px) and (prefers-color-scheme:light)" srcset="assets/readme/standings-phone-light.svg">
  <source media="(prefers-color-scheme:dark)" srcset="assets/readme/standings-dark.svg">
  <img src="assets/readme/standings-light.svg" width="100%" alt="Average score per game, top ten. First 2,164. Second, this agent, 2,052. Third 1,964. Fourth 1,869. Tenth 1,522.">
</picture>
</p>

The agent played ten games as team "group 99", each with two to six players.

- **Six wins**, three losses and one game that nobody won.
- **9.5 of 10 pins home on average**, the highest of all teams.
- **1,000 points** go to the winner of a game, on top of points for pins, distance, moves and time.

Every number can be recomputed from the round files in [`tournament 22 Mai`](tournament%2022%20Mai).

## How it plays

The server gives two seconds for a move. The agent keeps a ladder of methods and steps down when time runs out or something fails, so it always answers with a legal move.

1. **Tree search with the network.** Monte Carlo tree search, guided by a residual network with 9 blocks of 96 filters. A small recurrent module adjusts the result.
2. **A faster, batched search** with the same network.
3. **The network alone**, without search.
4. **A hand-written heuristic** that looks one move ahead.
5. **A greedy rule**, and after that any legal move.

After 70 moves of its own it asks the heuristic first, because the network tends to move back and forth when the board fills up. It stops itself at 1.6 seconds a move and at 90 per cent of its share of the game clock. The code is in [`multi system tournament/player.py`](multi%20system%20tournament/player.py).

## How it was trained

The first attempts used PPO. The versions after it follow AlphaZero.

1. **Warm start.** The network first learns from games played by the heuristic, with noise added for variety.
2. **Self-play.** It then plays itself, earlier versions of itself and the heuristic, and learns from what the search found.
3. **More than two players.** The last runs draw the number of players for each game, from two to six, and learn from every seat at the table.

The repository also has two other network designs, a [graph attention network](src/network/gateau.py) and a [transformer over pins](src/network/pin_transformer.py), and a [Gumbel search](src/search/gumbel_mcts.py) that needs fewer simulations.

## An idea that did not hold

Search-Conditioned Modulation (SCM) is a recurrent module with 367,000 parameters. It reads the search statistics after each turn, remembers them through the game, and nudges the network's move preferences. The question was whether it learns something useful about how a game is going.

<p>
<picture>
  <source media="(max-width:640px) and (prefers-color-scheme:dark)" srcset="assets/readme/scm-phone-dark.svg">
  <source media="(max-width:640px) and (prefers-color-scheme:light)" srcset="assets/readme/scm-phone-light.svg">
  <source media="(prefers-color-scheme:dark)" srcset="assets/readme/scm-dark.svg">
  <img src="assets/readme/scm-light.svg" width="100%" alt="Average pins home out of ten. Agent as trained 7.00. With SCM trained 7.53, untrained 7.59, neutral 7.42, with random noise 7.53.">
</picture>
</p>

The agent did better with the module. It did just as well with an untrained copy of the module, or with plain random noise. The likely reason for the gain is that any small disturbance breaks the agent's fixed habits. In this test nothing showed that the trained module had learned something extra. The [full note](https://github.com/yasinhessnawi1/reinforcement-learning-on-chinese-checkers/blob/6ad8e86e4c08a22b25b95637f874e50a5fa9b04a/results_note.md) has every condition and test.

## Run it

```bash
pip install -r requirements.txt
```

This starts a game between two copies of the agent on your own computer. The same network that played the tournament is included.

```bash
cd "multi system single machine minimal"
python game.py                          # terminal 1, then type: create
CC_HOST=127.0.0.1 python player.py      # terminals 2 and 3, one player each
```

Each player asks for a name, and starts when you press Enter. Without PyTorch the agent still plays, with the heuristic alone. The version that ran on the day is in `multi system tournament`, and it also needs pandas and a file with the round's teams.

To train from the start:

```bash
python scripts/run_alphazero.py warmstart --num-games 5000
python scripts/run_alphazero.py train --help
```

The tests are in [`tests`](tests) and run with `python -m pytest tests`.

## Where things are

| Folder | Content |
| --- | --- |
| `src/env` | The board, legal moves and the encoding the network sees |
| `src/network` | The networks and the SCM module |
| `src/search` | Tree search: standard, batched and Gumbel |
| `src/training` | PPO, warm start, self-play and SCM training |
| `src/agents` | Greedy, heuristic and random players |
| `scripts` | Training, matches between agents and checks |
| `tournament 22 Mai` | Logs and scores of the tournament |
| `single system`, `multi system …` | The course's game engine and server, with the agent as a player |

## Limits

- The tournament was one day and ten games per team, so the order of teams close together says little.
- The SCM comparison used a greedy opponent and two players. It had one trained copy of the module, which was trained with an earlier version of the network.
- Most checkpoints from training are not in the repository.
