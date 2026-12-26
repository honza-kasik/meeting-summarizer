import sys
from pathlib import Path

# The analyzer runs as a script, so it imports its sibling modules directly
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analyzer"))
