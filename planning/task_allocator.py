import random

def allocate_tasks(robots, humans, trust_model):
    assignments = {}
    tasks = ["Task_A", "Task_B"]

    for task in tasks:
        best_score = float("inf")   # start with worst possible score
        best_robot = None

        for robot in robots:
            for human in humans:
                trust = trust_model.get_trust(human)

                # Scoring formula: lower score = better assignment
                # Higher trust reduces the score (makes robot more willing to act)
                # Random noise prevents deterministic ties
                score = (
                    robot["cost"]
                    - (trust * 4)
                    + random.uniform(0, 1)
                )

                if score < best_score:
                    best_score = score
                    best_robot = robot["id"]

        assignments[task] = best_robot

    return assignments
