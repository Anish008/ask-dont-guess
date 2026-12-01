"""Run baseline comparison with 2 methods on 100 examples (50 per dataset)."""
# ruff: noqa: E402, T201

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from adg.config.loader import load_config
from adg.data import load_mixed_sample
from adg.experiments import RunConfig, run_experiment, save_results
from adg.llm.hf_backend import HFLLMBackend
from adg.methods.always_answer import AlwaysAnswer
from adg.methods.ask_if_unclear import AskIfUnclear
from adg.nli.hf_nli import HFNLIScorer

print("\n" + "=" * 80)
print("Baseline Comparison: 2 Methods on 100 Examples")
print("=" * 80 + "\n")

# ==============================================================================
# Configuration
# ==============================================================================

RUN_NAME = "baseline_50"
N_PER_DATASET = 50  # 50 examples per dataset = 100 total
OUTPUT_DIR = Path("results") / RUN_NAME

config = RunConfig(
    run_name=RUN_NAME,
    output_dir=OUTPUT_DIR,
    n_examples=N_PER_DATASET,
    seed=42,
)

print(f"Run: {config.run_name}")
print(f"Examples: {N_PER_DATASET} per dataset")
print(f"Output: {config.output_dir}\n")

# ==============================================================================
# Load data
# ==============================================================================

print("-" * 80)
print("Loading data...")
print("-" * 80 + "\n")

datasets = load_mixed_sample(n_per_dataset=N_PER_DATASET, seed=config.seed)

# Combine all examples
all_examples = []
for dataset_name, examples in datasets.items():
    all_examples.extend(examples)
    print(f"  {dataset_name}: {len(examples)} examples")

print(f"\n[OK] Total: {len(all_examples)} examples\n")

# ==============================================================================
# Load backends
# ==============================================================================

print("-" * 80)
print("Loading backends...")
print("-" * 80 + "\n")

llm_config = load_config(Path("configs/base.yaml"))

llm = HFLLMBackend(llm_config)
print("[OK] LLM loaded")

nli = HFNLIScorer(llm_config)
print("[OK] NLI loaded\n")

# ==============================================================================
# Create methods
# ==============================================================================

print("-" * 80)
print("Creating methods...")
print("-" * 80 + "\n")

methods = [
    AlwaysAnswer(llm),
    AskIfUnclear(llm),
]

for method in methods:
    print(f"  - {method.name}")

print()

# ==============================================================================
# Run experiment
# ==============================================================================

print("-" * 80)
print("Running experiment...")
print("-" * 80 + "\n")

results = run_experiment(
    methods=methods,
    examples=all_examples,
    config=config,
)

# ==============================================================================
# Display results
# ==============================================================================

print("\n" + "=" * 80)
print("Results")
print("=" * 80 + "\n")

print(f"Run: {results.run_name}")
print(f"Examples: {results.methods[0].n_examples}")
print(f"  Ambiguous: {results.methods[0].n_ambiguous}")
print(f"  Clear: {results.methods[0].n_clear}\n")

print("-" * 80)
print(f"{'Method':<20} {'3-way Acc':>10} {'ASK F1':>10} {'Ans EM':>10} {'Ans F1':>10}")
print("-" * 80)

for m in results.methods:
    print(
        f"{m.method_name:<20} {m.three_way_accuracy:>10.3f} {m.ask_f1:>10.3f} "
        f"{m.answer_em:>10.3f} {m.answer_f1:>10.3f}"
    )

print("-" * 80 + "\n")

# ==============================================================================
# Save results
# ==============================================================================

print("-" * 80)
print("Saving results...")
print("-" * 80 + "\n")

save_results(results, config.output_dir)

print(f"\n[OK] Results saved to {config.output_dir}\n")

# Show files created
for f in sorted(config.output_dir.glob("*")):
    print(f"  - {f.name}")

# ==============================================================================
# Cleanup
# ==============================================================================

print("\n" + "-" * 80)
print("Cleanup...")
llm.close()
nli.close()
print("[OK] Done\n")
