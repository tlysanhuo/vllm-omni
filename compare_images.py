"""Compare decoded outputs and emit revision-bound, shareable measurements."""
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image

root = Path(__file__).resolve().parent
sides = ("baseline", "candidate")
results = {d: json.loads((root / d / "run.json").read_text()) for d in sides}
case_ids = ["warmup", "t2i_2k", "edit_2k", "t2i_16mp", "edit_16mp"]
for d, run in results.items():
    assert run["status"] == "generated" and [c["id"] for c in run["cases"]] == case_ids
    assert not run["source_modified"]
    with Image.open(root / d / "input.png") as im:
        assert im.mode == "RGB" and im.size == (1024, 1024)
assert (root / "candidate/input.png").read_bytes() == (root / "baseline/input.png").read_bytes()
checks = []
for idx, case in enumerate(case_ids):
    hashes = []
    for d in sides:
        row = results[d]["cases"][idx]
        with Image.open(root / d / (case + ".png")) as im:
            assert im.format == "PNG" and im.mode == "RGB" and im.size == (row["width"], row["height"])
            digest = sha256(im.tobytes()).hexdigest()
        assert digest == row["rgb_sha256"]
        hashes.append(digest)
    checks.append({"case": case, "equal_rgb": hashes[0] == hashes[1], "hashes": hashes})
print(json.dumps(checks, indent=2))
if not all(c["equal_rgb"] for c in checks):
    raise SystemExit(1)
