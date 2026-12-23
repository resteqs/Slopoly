# Meeting Sebastian (11.11.2026)

## Algorithm Choice: PPO

- Sticking with PPO as the primary algorithm
  - Stable and reliable, but unlikely to produce a "world champion" agent
  - Value-based methods (e.g., Q-learning) likely to struggle: environment has non-stationary elements due to multi-agent dynamics
- Action masking to be added, since not all moves are legal at all times
- Non-Markovian elements (e.g., jail on triple doubles) assessed as low risk
  - Agent has no influence over dice rolls, so no decision to learn there

## Action and Observation Space Design

- Actions = only strategic choices the agent can make
  - Mandatory events (dice rolls, paying rent) are environment transitions, not actions
- Observation space encoding needs careful design, especially for variable player counts
  - One-hot encoding breaks when new players are added (unseen weight activations)
  - Solution: design observation space to be player-count-agnostic from the start

## Simplified Ruleset

- Starting with 2 players only
- Mortgages removed: agents simply lose if they run out of cash
- Public open trading between agents considered but likely too complex for now
  - Bidding with discrete steps (e.g., +10, +50) floated as a simplification if revisited
- Recommendation: prove learning is possible with simple rules before adding complexity

## Architecture Roadmap

- Start with **MLP** backbone for PPO
- Later: experiment with **GRUs** for memory (e.g., modeling opponent personality/behavior)
- **Transformer** backbone worth exploring when scaling to 3–4+ players
  - MLP likely to break with variable player counts due to fixed input dimensions

## Implementation Plan and Next Steps

- Plan to implement PPO by hand first, before falling back to Stable Baselines
  - Advisor recommends understanding the core algorithm deeply, especially key parts
  - UI/rendering done with AI assistance is fine; algorithm itself should be hand-coded
- Biweekly meeting cadence to continue

## Next Steps

- **Propose two alternative meeting time slots** (Raffi): Raffi to email the advisor with two options due to scheduling conflict with the exercise session.
