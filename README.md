# Slopoly

RL and LLM agents mastering the game of Monopoly (German edition, simplified rules), plus **Slopoly**, a replay viewer for watching games.

![Slopoly replay viewer: board, player seats with deed cards, cash chart and event log](docs/img/slopoly.png)

| Folder | What |
|---|---|
| [`engine/`](engine/README.md) | Python/NumPy game engine, random play, replay export |
| [`rl/`](rl/README.md) | PPO agents (package `slopoly_rl`), written by the team |
| [`experiments/`](experiments/README.md) | Experiment analysis notebooks with plots from W&B |
| [`viewer/`](viewer/README.md) | Replay viewer (Vite + React + TS), builds to a single `index.html` |
| [`docs/game_state.md`](docs/game_state.md) | Contract: state layout, actions, events, replay format |
| `replays/` | Sample replays (`*.replay.jsonl`) and training logs (`*.games.jsonl`) |

Contributing: [CONTRIBUTING.md](CONTRIBUTING.md) · AI agents: [AGENTS.md](AGENTS.md)

## Timeline

Goal: four agents playing at one table, trained with our own PPO, compared with Stable-Baselines3 and with Claude, and written up by **31 January 2027**. Sprints run Wednesday to Wednesday; the work for each one is on the [project board](https://github.com/users/resteqs/projects/6).

```mermaid
gantt
    title Slopoly until 31 Jan 2027
    dateFormat YYYY-MM-DD
    axisFormat %d %b
    section Sprints
    Sprint 1 · Engine and viewer           :done, s1, 2026-11-11, 14d
    Sprint 2 · PPO components              :done, s2, 2026-11-25, 14d
    Sprint 3 · First training run          :active, s3, 2026-12-09, 14d
    Sprint 4 · 4-player pipeline           :s4, 2026-12-23, 14d
    Sprint 5 · Training and comparisons    :s5, 2027-01-06, 14d
    Sprint 6 · Final runs                  :s6, 2027-01-20, 6d
    Report and presentation                :rep, 2027-01-26, 6d
    section Milestones
    M1 First agent beats random            :milestone, m1, 2026-12-23, 0d
    M2 4-player pipeline                   :milestone, m2, 2027-01-06, 0d
    M3 Trained agents and comparisons      :milestone, m3, 2027-01-20, 0d
    M4 Code freeze                         :milestone, m4, 2027-01-26, 0d
    M5 Report and presentation             :milestone, m5, 2027-01-31, 0d
```

| Date | Milestone | Done when |
|---|---|---|
| 23 Dec 2026 | [M1: First agent beats random](https://github.com/resteqs/Slopoly/milestone/1) | PPO pipeline merged, passes the probe environments, >90% win rate vs. random over 3 seeds (2 players) |
| 6 Jan 2027 | [M2: 4-player pipeline](https://github.com/resteqs/Slopoly/milestone/2) | Engine, observation, collector with opponent pool, rank reward and evaluation work for 2-4 players |
| 20 Jan 2027 | [M3: Trained agents and comparisons](https://github.com/resteqs/Slopoly/milestone/3) | 4-player agents and personality agents trained; comparison with Stable-Baselines3 done |
| 26 Jan 2027 | [M4: Code freeze](https://github.com/resteqs/Slopoly/milestone/4) | Final tournament and Claude comparison finished; no new features after this date |
| 31 Jan 2027 | [M5: Report and presentation](https://github.com/resteqs/Slopoly/milestone/5) | Report and presentation submitted |

Board icons derived from [Monopoly Kit](https://www.figma.com/community/file/1369415023799516229/monopoly-kit) by Cammy Hogg, CC BY 4.0.
