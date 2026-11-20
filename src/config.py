from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]      
RAW = ROOT / "data" / "raw"                     
PROCESSED = ROOT / "data" / "processed"         
SAMPLE = ROOT / "data" / "sample"               


API_URL = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "DTU-02807-wiki-abuse-project (s243056@student.dtu.dk)"
