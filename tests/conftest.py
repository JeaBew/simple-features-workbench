import sys
from pathlib import Path

# Die App-Module liegen in simple-features-workbench/ (kein Paket, Bindestrich im Namen)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "simple-features-workbench"))
