import math

class RobotController:
    def __init__(self):
        # Tracks who the robot followed last step
        self.current_target = None

    def distance(self, p1, p2):
        return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

    def compute_score(self, human_id, trust, position, robot_pos, emotion_score):
        # --------------------------------------------------------
        # FIX 2: REDUCED STABILITY WEIGHT
        #
        # OLD weights: trust=0.5, distance=0.2, emotion=0.1, stability=0.2
        # PROBLEM: stability at 0.20 created strong lock-in — once the
        # robot chose H1, it almost never switched even when H1 failed
        # repeatedly. This made the robot look inflexible and made
        # results look better than they were (robot kept "winning" by
        # staying on H1 regardless of what H1 actually did).
        #
        # NEW weights: trust=0.55, distance=0.20, emotion=0.15, stability=0.10
        # Trust gets more weight — the main signal should dominate.
        # Stability drops to 0.10 — enough to prevent jitter but not
        # enough to override meaningful trust differences.
        # This means the robot CAN switch when another human genuinely
        # outperforms the current target over several steps.
        # --------------------------------------------------------
        w_trust     = 0.55   # increased — trust is the primary signal
        w_distance  = 0.20   # unchanged
        w_emotion   = 0.15   # slightly increased
        w_stability = 0.10   # reduced from 0.20 — prevents excessive lock-in

        # Distance: closer = higher score (inverse relationship)
        dist = self.distance(position, robot_pos)
        dist_score = 1 / (1 + dist)

        # Stability bonus: 1 if same as last step, 0 otherwise
        stability_bonus = 1 if self.current_target == human_id else 0

        score = (
            w_trust     * trust +
            w_distance  * dist_score +
            w_emotion   * emotion_score +
            w_stability * stability_bonus
        )

        return score

    def decide_action(self, trust_scores, positions, emotion_scores):
        robot_pos = (0, 0)
        scores = {}

        for human_id in trust_scores:
            trust = trust_scores[human_id]
            pos   = positions.get(human_id, (0, 0))
            emo   = emotion_scores.get(human_id, 0.5)

            scores[human_id] = self.compute_score(
                human_id, trust, pos, robot_pos, emo
            )

        best_human = max(scores, key=scores.get)
        best_score = scores[best_human]

        if best_score > 0.6:
            action = "FOLLOW"
        elif best_score < 0.3:
            action = "IGNORE"
        else:
            action = "WAIT"

        self.current_target = best_human
        return action, best_human, scores

    def execute(self, action, human_id):
        if action == "FOLLOW":
            print(f"  Robot -> Following {human_id}")
        elif action == "IGNORE":
            print("  Robot -> Ignoring all (low trust)")
        else:
            print("  Robot -> Waiting (uncertain)")