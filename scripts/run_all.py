"""
run_all.py
==========
Master runner for the analysis pipeline.
Runs scripts 01, 03, 04 automatically.
Script 02 (BERTopic + LLM) should be run separately on Colab.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    print("=" * 70)
    print("  AI Companion Normalization — Analysis Pipeline")
    print("=" * 70)
    total_start = time.time()

    # ── Step 1: Load data ──────────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("  STEP 1: Loading and preprocessing data")
    print("─" * 70)
    t0 = time.time()
    from importlib import import_module
    data_loader = import_module("01_data_loader")
    df = data_loader.load_data()
    print(f"  ⏱  Data loading took {time.time() - t0:.1f}s")

    # ── Step 2: Normalization markers ──────────────────────────────────────
    print("\n" + "─" * 70)
    print("  STEP 2: Normalization markers analysis")
    print("─" * 70)
    t0 = time.time()
    markers = import_module("03_normalization_markers")
    df = markers.run_analysis(df)
    print(f"  ⏱  Markers analysis took {time.time() - t0:.1f}s")

    # ── Step 3: Comprehensive visualizations ───────────────────────────────
    print("\n" + "─" * 70)
    print("  STEP 3: Comprehensive visualizations")
    print("─" * 70)
    t0 = time.time()
    vis = import_module("04_visualizations")
    vis.generate_all_visualizations()
    print(f"  ⏱  Visualizations took {time.time() - t0:.1f}s")

    # ── Summary ────────────────────────────────────────────────────────────
    total_time = time.time() - total_start
    print("\n" + "=" * 70)
    print(f"  ✅ Pipeline complete! Total time: {total_time:.1f}s")
    print(f"  📁 Outputs: {data_loader.OUTPUT_DIR}")
    print()
    print("  Generated files:")
    for f in sorted(data_loader.OUTPUT_DIR.iterdir()):
        if f.is_file():
            size_mb = f.stat().st_size / 1024 / 1024
            print(f"    • {f.name} ({size_mb:.1f} MB)" if size_mb > 0.1 else f"    • {f.name}")
    print()
    print("  ℹ️  To run BERTopic + LLM topic modeling, run separately on Colab:")
    print("     python scripts/02_bertopic_temporal.py")
    print("=" * 70)


if __name__ == "__main__":
    main()
