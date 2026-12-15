"""Makes the fleetsize package importable when a script is run from the repository root or from experiments/."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
RESULTS = os.path.join(ROOT, 'results')
