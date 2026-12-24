"""Install the published T2 + L9 statistics into a separate T2-only training bundle."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CALIBRATION = ROOT / "configs/lambda0/posttrain/partymimic_t2/t2_v1_l9norm.stats.json"
T2 = "huscale_t2_sparse5"
# Fingerprints of the original v1 metadata, also archived by ckpt-20000.
SOURCE = {
    "manifest.json": "7a68e5f91eeaccc8f1e4390063d9f842afaca300d6f9fb03d44f1d853d04e3ab",
    f"train/{T2}.json": "86d2a8d7c3a07cf485a270a082e637863d64f8d914448662e6b4a228de05b19d",
    f"validation/{T2}.json": "7818aa1c0dacecb117764f381e677667262631ae8b269777cc7e90deb6a2f16f",
    f"stats/{T2}.json": "413e2024b245b29b050469a1ed8af94ab2f92974ef9e11c7a134596e47e50213",
}
STATS_SHA256 = "e9cef89e7e6790c97ffd2c47709b4f441a886d62e080438783508f51dbe39dfc"


def prepare(root):
    source = root / "t2_120_bundle"
    output = root / "t2_120_l9norm_bundle"
    if not (root / "t2_120").is_dir():
        raise FileNotFoundError(root / "t2_120")
    files = {}
    for name, digest in SOURCE.items():
        path = source / name
        files[name] = path.read_bytes()
        if hashlib.sha256(files[name]).hexdigest() != digest:
            raise ValueError(f"Expected the unchanged T2 v1 bundle. Check {path}")

    stats = CALIBRATION.read_bytes()
    if hashlib.sha256(stats).hexdigest() != STATS_SHA256:
        raise ValueError(f"Unexpected T2 + L9 calibration: {CALIBRATION}")
    manifest = json.loads(files["manifest.json"])
    manifest["datasets"][T2]["normalization_group"] = json.loads(stats)["normalization_group"]
    files["manifest.json"] = json.dumps(manifest, indent=2).encode()
    files[f"stats/{T2}.json"] = stats

    if output.exists():
        existing = {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()}
        if existing != files.keys() or any((output / k).read_bytes() != v for k, v in files.items()):
            raise FileExistsError(f"Refusing to overwrite a different bundle: {output}")
        return output
    with tempfile.TemporaryDirectory(dir=root, prefix=".t2-l9norm-") as tmp:
        for name, payload in files.items():
            path = Path(tmp) / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(payload)
        Path(tmp).rename(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/t2_v1")
    bundle = prepare(parser.parse_args().data_root)
    print(f"Ready: {bundle} (T2 118 train / 2 validation, T2 + L9 normalization)")
