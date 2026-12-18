"""Verify selected source file integrity and measured positive effects on CPU."""
import hashlib,json
from pathlib import Path
content=Path(__file__).resolve().parents[2]
root=content.parent
manifest=json.loads((root/"SOURCE.json").read_text())
for item in manifest["source_files"]:
    if "public_path" in item:
        actual=hashlib.sha256((root/item["public_path"]).read_bytes()).hexdigest()
        assert actual==item["public_sha256"], item["public_path"]
data=json.loads((content/"items/result/summary.json").read_text())
for arm in data["measurements"]:
    if "control" in arm and "candidate" in arm:
        assert arm["control"]>0 and arm["candidate"]>0
        assert arm["candidate"]<arm["control"] if arm["direction"]=="lower" else arm["candidate"]>arm["control"],arm
        assert arm["correctness"]
print(data["id"],":",len(data["measurements"]),"selected measured rows; source projection hashes pass")
