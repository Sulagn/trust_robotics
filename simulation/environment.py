"""
simulation/environment.py

Generates the simulated world for TRUST-HRI.

CHANGE 3: Added H3 — a third human with 50% reliability,
sitting between H1 (67%) and H2 (33%).
This tests whether the system correctly ranks three agents.

Reliability design:
  H1: 2/3 success rate → most reliable
  H3: 1/2 success rate → moderately reliable
  H2: 1/3 success rate → least reliable

Expected trust ordering after learning: H1 > H3 > H2
"""

import random


def simulate_environment():

    # --------------------------------------------------------
    # CHANGE 3: Three humans instead of two
    # H3 added with 50% success rate and mid-range emotion
    # --------------------------------------------------------
    humans = ["H1", "H2", "H3"]

    # Two robots with different deployment costs
    robots = [
        {"id": "R1", "cost": 5},
        {"id": "R2", "cost": 7}
    ]

    outcomes = []

    for _ in range(10):
        outcome = {
            # H1: most reliable — 2/3 success, positive emotion range
            "H1": (
                random.choice([True, True, False]),
                random.uniform(0.6, 1.0)
            ),
            # H2: least reliable — 1/3 success, lower emotion range
            "H2": (
                random.choice([True, False, False]),
                random.uniform(0.2, 0.7)
            ),
            # H3: moderately reliable — 1/2 success, mid emotion range
            # This is the new addition — tests 3-agent ranking
            "H3": (
                random.choice([True, False]),
                random.uniform(0.4, 0.8)
            )
        }
        outcomes.append(outcome)

    # Returns human IDs, robot specs, and 10 pre-generated outcomes
    return humans, robots, outcomes
