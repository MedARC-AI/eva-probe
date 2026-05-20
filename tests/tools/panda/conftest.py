import sys
from pathlib import Path

# Add tools/panda/ to sys.path so test files can import generate_manifests
# and aggregate_kfold_results directly as top-level modules.
sys.path.insert(0, str(Path(__file__).parents[3] / "tools" / "panda"))
