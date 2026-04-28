"""
models/trust_model.py

Core trust update algorithm for TRUST-HRI.

Trust score range: [0.20, 0.85]
  - 0.20 minimum prevents permanent distrust
  - 0.85 maximum prevents blind trust
  - 0.50 neutral starting point

Update formula:
  t = current_trust
  t += +0.12 (success) or -0.07 (failure)
  t += (emotion_score - 0.5) x 0.08
  t += (recent_5_avg  - 0.5) x 0.20
  [noise only if two agents are within 0.03 of each other]
  t  = 0.7 x old_trust + 0.3 x t    (temporal smoothing)
  t  = clamp(t, 0.20, 0.85)          (safety bounds)
"""

import random


class TrustModel:

    def __init__(self):
        # trust: {"H1": 0.62, "H2": 0.41, "H3": 0.53}
        self.trust = {}

        # history: {"H1": [1,1,0,1,1]} — last 5 outcomes
        self.history = {}

    def initialize(self, human_id):
        """
        Set starting trust to 0.5 (neutral).

        WHY 0.5: No prior information about this person.
        Starting at 0 = unfair. Starting at 1 = dangerous.
        0.5 = clean slate — the robot learns through observation.
        """
        self.trust[human_id] = 0.5
        self.history[human_id] = []

    def update(self, human_id, success, emotion_score):
        """
        Update trust for one human based on one interaction.

        Args:
            human_id:      string ID like "H1"
            success:       bool — did this person's action succeed?
            emotion_score: float 0-1 — emotional state this step
        """
        t = self.trust[human_id]

        # --------------------------------------------------------
        # INGREDIENT 1: Success or failure
        #
        # WHY asymmetric (+0.12 vs -0.07):
        # Trust should be slightly easier to build than to lose in
        # a single step — reflecting a reasonable benefit-of-the-doubt.
        # Consistent failure still causes trust to fall over time
        # because the history component (below) amplifies the pattern.
        # --------------------------------------------------------
        if success:
            t += 0.12
        else:
            t -= 0.07

        # --------------------------------------------------------
        # INGREDIENT 2: Emotion nudge
        #
        # Centred at 0.5:
        #   happy   (0.8) -> (0.8-0.5) x 0.08 = +0.024
        #   neutral (0.5) -> (0.5-0.5) x 0.08 =  0.000
        #   angry   (0.1) -> (0.1-0.5) x 0.08 = -0.032
        #
        # WHY weight 0.08 (small):
        # Emotion is a contextual cue — useful but not dominant.
        # A pattern of behaviour (history) is more reliable than
        # a single emotional expression.
        # --------------------------------------------------------
        t += (emotion_score - 0.5) * 0.08

        # --------------------------------------------------------
        # INGREDIENT 3: Recent history memory (last 5 steps)
        #
        # WHY window of 5:
        # Short enough to respond to behaviour changes.
        # Long enough to smooth out single-step noise.
        #
        # WHY weight 0.20 (larger than emotion's 0.08):
        # Repeated behaviour patterns are more informative than
        # a single emotional expression.
        # --------------------------------------------------------
        self.history[human_id].append(1 if success else 0)
        if len(self.history[human_id]) > 5:
            self.history[human_id].pop(0)

        recent_avg = sum(self.history[human_id]) / len(self.history[human_id])
        t += (recent_avg - 0.5) * 0.20

        # --------------------------------------------------------
        # TEMPORAL SMOOTHING
        #
        # WHY: Trust changes gradually in real life — you don't
        # fully trust someone after one good moment or fully
        # distrust after one failure.
        #
        # FORMULA: 70% old value + 30% new calculation
        # Trust can only move ~30% of the gap per step.
        #
        # WHY 0.7/0.3:
        # Chosen to give stable curves without being too slow
        # to respond to genuine behaviour changes.
        # --------------------------------------------------------
        t = 0.7 * self.trust[human_id] + 0.3 * t

        # --------------------------------------------------------
        # SAFETY BOUNDS
        #
        # 0.20 minimum: prevents permanent distrust — even an
        #   unreliable person deserves a floor of consideration
        # 0.85 maximum: prevents blind trust — the robot should
        #   never follow someone unconditionally
        # --------------------------------------------------------
        t = max(0.20, min(0.85, t))

        self.trust[human_id] = t

    def apply_competition(self):
        """
        Separate trust scores that are too close together.

        WHY: If two humans have nearly identical scores (within 0.05),
        the robot cannot make a meaningful choice. This function
        slightly amplifies the difference so the system always has
        a clear decision signal.

        NOISE DESIGN (key improvement):
        Previously, random noise was added unconditionally on every
        update — this caused trust to fluctuate even when nothing
        meaningful changed (e.g. same emotion, same outcome pattern).

        Now noise is CONDITIONAL — it only activates here, inside
        apply_competition(), when two agents are genuinely close.
        This means:
          - Trust only changes when something real changes
          - Noise has a clear, defensible purpose (tie-breaking)
          - Results are more stable and reproducible
          - The system behaves more like a principled model
        """
        human_ids = list(self.trust.keys())
        if len(human_ids) < 2:
            return

        for i in range(len(human_ids)):
            for j in range(i + 1, len(human_ids)):
                h1 = human_ids[i]
                h2 = human_ids[j]
                diff = abs(self.trust[h1] - self.trust[h2])

                if diff < 0.05:
                    # Scores are dangerously close — two actions:
                    # 1. Push them apart structurally (competition)
                    # 2. Add small noise only NOW when it is needed
                    if self.trust[h1] >= self.trust[h2]:
                        self.trust[h1] = min(0.85, self.trust[h1] + 0.02)
                        self.trust[h2] = max(0.20, self.trust[h2] - 0.02)
                    else:
                        self.trust[h2] = min(0.85, self.trust[h2] + 0.02)
                        self.trust[h1] = max(0.20, self.trust[h1] - 0.02)

                    # Conditional noise — only fires when scores are close
                    # This prevents identical scores causing a decision tie
                    # while avoiding unnecessary fluctuation at other times
                    self.trust[h1] += random.uniform(-0.005, 0.005)
                    self.trust[h2] += random.uniform(-0.005, 0.005)

                    # Re-clamp after noise
                    self.trust[h1] = max(0.20, min(0.85, self.trust[h1]))
                    self.trust[h2] = max(0.20, min(0.85, self.trust[h2]))

    def get_trust(self, human_id):
        """Return trust score. Defaults to 0.5 if human not found."""
        return self.trust.get(human_id, 0.5)

    def get_all_trust(self):
        """Return all trust scores as a dictionary copy."""
        return dict(self.trust)