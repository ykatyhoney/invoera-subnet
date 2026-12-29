"""Baselines for the world-model tracks: the methods whose best score sets the bar a miner is paid above.

Track T1, hidden demand (no_stockout): invoera.baselines.panel holds C, B1, B2 and B3.
Tracks T2 to T4 (cwm-events/1): invoera.baselines.entries holds the panel entries, each answering every
query of a case: T2-share and T2-choice (remove, invoera.baselines.t2, on the day as the till's log
repaired by invoera.baselines.till), T3-snaive, T3-ets, T3-gbt and T3-stock (continue, t3), T4-clim and
T4-sim (state_loss and event, t4). Every method is fitted on one case's
record only. R0, the reference the skill is measured against, is in invoera.scores. One command runs
any of them on a case file:

  python -m invoera.baselines <C|B1|B2|B3|entry> <case.json> <answer.json> [--seed S]

B3 and T3-gbt need LightGBM; the others need only NumPy.
"""
