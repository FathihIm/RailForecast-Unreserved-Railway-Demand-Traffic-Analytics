r"""
Cek cepat artefak lokal hasil `train.py` agar langsung tahu apakah 100% selaras dengan `app.py` v4.
Jalankan di folder proyek (mis. D:\railforecast):
    python check_artifacts.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    print(f"=== RailForecast v4 Artifact Check ({ROOT}) ===")
    for folder in ("models", "data", "assets"):
        p = ROOT / folder
        print(f"\n[{folder}/]")
        if not p.exists():
            print("  (Folder belum ada)")
            continue
        files = sorted(x for x in p.iterdir() if x.is_file())
        if not files:
            print("  (Kosong)")
            continue
        for f in files:
            print(f"  - {f.name} ({f.stat().st_size:,} bytes)")

    meta_path = ROOT / "models" / "meta.json"
    print("\n[models/meta.json]")
    if not meta_path.exists():
        print("  TIDAK DITEMUKAN.")
        return

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    print("  Top-level keys:", list(meta.keys()))
    feats = meta.get("features") or meta.get("feature_names") or []
    print(f"  Jumlah features : {len(feats)}")
    if feats:
        print(f"  Contoh 10 fitur : {feats[:10]}")
    print(f"  class_names     : {meta.get('class_names')}")
    print(f"  thresholds      : {meta.get('thresholds')}")
    print(f"  split_sizes     : {meta.get('split_sizes')}")
    print(f"  raw_summary     : {meta.get('raw_summary')}")
    rp = meta.get("route_profiles")
    if isinstance(rp, dict):
        print(f"  route_profiles  : dict ({len(rp)} rute)")
        first_k = next(iter(rp.keys()), None)
        if first_k:
            print(f"    sample key    : {first_k!r} -> {list(rp[first_k].keys())[:8]}")
    elif isinstance(rp, list):
        print(f"  route_profiles  : list ({len(rp)} record)")
    else:
        print(f"  route_profiles  : {type(rp).__name__}")


if __name__ == "__main__":
    main()
