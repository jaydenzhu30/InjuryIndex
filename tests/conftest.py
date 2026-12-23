# Lets the tests import modules from src/ (e.g. `from features import ...`).
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
