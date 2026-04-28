import os
import random
import matplotlib.pyplot as plt
import numpy as np

from models.trust_model import TrustModel
from models.emotion_model import get_emotion_score
from robot_controller import RobotController
from simulation.environment import simulate_environment
from evaluation.metrics import compute_accuracy, compute_trust_variance, compute_adaptation_speed

NUM_RUNS  = 10
NUM_STEPS = 10
DISTRUST_THRESHOLD = 0.35

all_run_accuracies      = []
all_run_trust_histories = []
humans_ref              = None

print("=" * 55)
print("  TRUST-HRI Simulation")
print("=" * 55)

for run in range(1, NUM_RUNS + 1):

    humans, robots, outcomes = simulate_environment()
    humans_ref = humans

    trust_model = TrustModel()
    robot       = RobotController()

    for h in humans:
        trust_model.initialize(h)

    trust_history   = []
    selected_humans = []
    ground_truth    = []

    for step in range(NUM_STEPS):

        step_outcome  = outcomes[step]
        step_emotions = {}

        for h in humans:
            success, emotion_score = step_outcome[h]
            step_emotions[h] = emotion_score
            trust_model.update(h, success, emotion_score)

        trust_model.apply_competition()

        trust_scores = trust_model.get_all_trust()

        # Apply distrust threshold
        trusted_scores = {
            h: s for h, s in trust_scores.items()
            if s >= DISTRUST_THRESHOLD
        }

        if not trusted_scores:
            selected = "NONE"
        else:
            positions = {
                h: (random.uniform(0, 5), random.uniform(0, 5))
                for h in trusted_scores
            }
            action, selected, scores = robot.decide_action(
                trusted_scores, positions, step_emotions
            )

        selected_humans.append(selected)

        # --------------------------------------------------------
        # FIX 1: DYNAMIC GROUND TRUTH
        #
        # OLD (wrong): ground_truth.append("H1") every step
        # This forced accuracy to always measure "did robot pick H1?"
        # regardless of what actually happened that step.
        # Result: robot always picking H1 = 100% accuracy, which
        # is misleading and doesn't reflect real decision quality.
        #
        # NEW (correct): ground truth = whoever actually succeeded
        # this step, in order of designed reliability.
        # If H1 succeeded → correct answer is H1
        # If H1 failed but H3 succeeded → correct answer is H3
        # If only H2 succeeded → correct answer is H2
        # If nobody succeeded → correct answer is H1 (most reliable
        # by design, so still best long-term choice)
        #
        # This makes accuracy genuinely meaningful — the robot is
        # rewarded for tracking real performance, not just always
        # picking the same person.
        # --------------------------------------------------------
        h1_success = step_outcome["H1"][0]
        h3_success = step_outcome.get("H3", (False, 0))[0]
        h2_success = step_outcome["H2"][0]

        if h1_success:
            ground_truth.append("H1")
        elif h3_success:
            ground_truth.append("H3")
        elif h2_success:
            ground_truth.append("H2")
        else:
            # Nobody succeeded — default to most reliable by design
            ground_truth.append("H1")

        trust_history.append(dict(trust_scores))

    run_accuracy = compute_accuracy(selected_humans, ground_truth)
    all_run_accuracies.append(run_accuracy)
    all_run_trust_histories.append(trust_history)

    if run == 1:
        print(f"\n  Run 1 step-by-step:")
        print(f"  {'Step':<5} {'H1':>7} {'H2':>7} {'H3':>7}  {'Picked':<6}  {'Truth':<6}  Correct?")
        print(f"  {'-'*58}")
        for i, sc in enumerate(trust_history):
            picked  = selected_humans[i]
            truth   = ground_truth[i]
            correct = "YES" if picked == truth else "no"
            print(f"  {i+1:<5} {sc.get('H1',0):>7.3f} {sc.get('H2',0):>7.3f} {sc.get('H3',0):>7.3f}  {picked:<6}  {truth:<6}  {correct}")

    print(f"\n  Run {run:2d} accuracy: {run_accuracy * 100:.1f}%")

# Averaged results
mean_acc    = np.mean(all_run_accuracies)
std_acc     = np.std(all_run_accuracies)
min_acc     = np.min(all_run_accuracies)
max_acc     = np.max(all_run_accuracies)
baseline    = 1.0 / len(humans_ref)
improvement = mean_acc - baseline

print("\n" + "=" * 55)
print("  EVALUATION RESULTS  (across 10 runs)")
print("=" * 55)
print(f"  Mean accuracy:     {mean_acc * 100:.1f}%")
print(f"  Std deviation:     {std_acc  * 100:.1f}%")
print(f"  Range:             {min_acc  * 100:.1f}% - {max_acc * 100:.1f}%")
print(f"  Random baseline:   {baseline * 100:.1f}%")
sign = "+" if improvement >= 0 else ""
print(f"  Improvement:       {sign}{improvement * 100:.1f}%")

print("\n  Per-agent statistics (run 1):")
rep = all_run_trust_histories[0]
for h in humans_ref:
    var   = compute_trust_variance(rep, h)
    speed = compute_adaptation_speed(rep, h, threshold=0.65)
    print(f"  {h} -> variance: {var:.4f}   adaptation step: {speed}")

# Plot
os.makedirs("data/logs",  exist_ok=True)
os.makedirs("data/plots", exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(
    "TRUST-HRI: Trust Evolution and Accuracy Analysis\n"
    "Sulagna Routray — OUTR Bhubaneswar",
    fontsize=13, fontweight="bold"
)

ax1 = axes[0]
colors  = {"H1": "#2563EB", "H2": "#DC2626", "H3": "#16A34A"}
markers = {"H1": "o",       "H2": "s",       "H3": "^"}

for h in humans_ref:
    avg_per_step = [
        np.mean([rh[step][h] for rh in all_run_trust_histories])
        for step in range(NUM_STEPS)
    ]
    ax1.plot(
        range(1, NUM_STEPS + 1), avg_per_step,
        marker=markers.get(h, "o"),
        label=h,
        color=colors.get(h, "gray"),
        linewidth=2, markersize=6
    )

ax1.axhline(y=0.50, color="gray",   linestyle="--", linewidth=1,
            label="Neutral (0.50)")
ax1.axhline(y=DISTRUST_THRESHOLD, color="orange", linestyle=":", linewidth=1.5,
            label=f"Distrust threshold ({DISTRUST_THRESHOLD})")
ax1.set_xlabel("Time step", fontsize=11)
ax1.set_ylabel("Trust score", fontsize=11)
ax1.set_title("Average trust evolution over 10 runs", fontsize=11)
ax1.set_ylim(0.15, 0.90)
ax1.set_xticks(range(1, NUM_STEPS + 1))
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)

ax2 = axes[1]
bar_colors = ["#2563EB" if a >= baseline else "#DC2626"
              for a in all_run_accuracies]
ax2.bar(range(1, NUM_RUNS + 1), [a * 100 for a in all_run_accuracies],
        color=bar_colors, alpha=0.85, edgecolor="white", width=0.6)
ax2.axhline(y=baseline  * 100, color="gray",    linestyle="--", linewidth=1.5,
            label=f"Random baseline ({baseline*100:.0f}%)")
ax2.axhline(y=mean_acc  * 100, color="#16A34A", linestyle="-",  linewidth=2,
            label=f"Mean accuracy ({mean_acc*100:.1f}%)")
ax2.set_xlabel("Run number", fontsize=11)
ax2.set_ylabel("Accuracy (%)", fontsize=11)
ax2.set_title("Decision accuracy across 10 independent runs", fontsize=11)
ax2.set_ylim(0, 115)
ax2.set_xticks(range(1, NUM_RUNS + 1))
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plot_path = "data/plots/trust_analysis.png"
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"\n  Plot saved to {plot_path}")

# Structured log
log_path = "data/logs/run_results.txt"
with open(log_path, "w") as f:
    f.write("=" * 55 + "\n")
    f.write("  TRUST-HRI Simulation Results\n")
    f.write("=" * 55 + "\n\n")
    f.write(f"  Humans:             {', '.join(humans_ref)}\n")
    f.write(f"  Runs:               {NUM_RUNS}\n")
    f.write(f"  Steps per run:      {NUM_STEPS}\n")
    f.write(f"  Distrust threshold: {DISTRUST_THRESHOLD}\n")
    f.write(f"  Ground truth:       Dynamic (based on actual step outcomes)\n\n")
    f.write("  Per-run accuracy:\n")
    for i, acc in enumerate(all_run_accuracies, 1):
        bar = "#" * int(acc * 20)
        f.write(f"    Run {i:2d}: {acc*100:5.1f}%  {bar}\n")
    f.write(f"\n  Mean:        {mean_acc * 100:.1f}%\n")
    f.write(f"  Std dev:     {std_acc  * 100:.1f}%\n")
    f.write(f"  Range:       {min_acc  * 100:.1f}% - {max_acc * 100:.1f}%\n")
    f.write(f"  Baseline:    {baseline * 100:.1f}%\n")
    f.write(f"  Improvement: {sign}{improvement * 100:.1f}%\n\n")
    f.write("  Trust history — Run 1:\n")
    f.write(f"  {'Step':<5}")
    for h in humans_ref:
        f.write(f"  {h:>7}")
    f.write("   Picked   Truth    Correct?\n")
    f.write("  " + "-" * 52 + "\n")
    for i, sc in enumerate(all_run_trust_histories[0]):
        best    = max(sc, key=sc.get)
        truth   = ground_truth[i] if i < len(ground_truth) else "H1"
        correct = "YES" if best == truth else "no"
        f.write(f"  {i+1:<5}")
        for h in humans_ref:
            f.write(f"  {sc.get(h,0):>7.3f}")
        f.write(f"   {best:<6}   {truth:<6}   {correct}\n")

print(f"  Log saved to {log_path}")
print("\n  Done.")