"""configs/<tag>_<var>_f<k>.yaml = configs/kf30_<var>_f<k>.yaml + motion descriptions (VARIANTS below).

User decision 2026-10-16: add text describing HOW each fall happens (f01 slip: lower body moves fast, upper
body lags; f02 trip: lower body stops, upper body keeps its forward momentum), English, only f01 and f02
(normal / f03 / f04 keep the short label), only fold 4, baseline / 1A / 1B / 1C; everything else = kf30.
Compare with results/kf30_<var>_f4.
2026-10-16 (later): kf30descf02 = the same f02 description only; f01 keeps the short label.
2026-10-16 (later): kf30desc also on folds 0-3 (python scripts/make_desc_configs.py kf30desc 0 1 2 3).
Usage: make_desc_configs.py [TAG [FOLD ...]]  (default: every VARIANT, fold 4).
"""
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DESCRIPTIONS = {
    "f01": "slipping and falling: the lower body moves quickly while the upper body stays behind, "
           "then the whole body drops down",
    "f02": "tripping and falling: the lower body suddenly stops while the upper body keeps moving forward "
           "with momentum, then the whole body drops down",
}
VARIANTS = {"kf30desc": DESCRIPTIONS, "kf30descf02": {"f02": DESCRIPTIONS["f02"]}}
HEADER = """# = configs/kf30_{var}_f{k}.yaml + experiment.text_descriptions for {classes}.
# scripts/make_desc_configs.py; user decision 2026-10-16.
"""

if __name__ == "__main__":
    tags = sys.argv[1:2] or list(VARIANTS)
    folds = [int(k) for k in sys.argv[2:]] or [4]
    for tag in tags:
        desc = VARIANTS[tag]
        for k in folds:
            for var in ("baseline", "exp1_classification_fixed", "exp1_detection_fixed", "exp1_both_fixed"):
                cfg = yaml.safe_load(open(ROOT / "configs" / f"kf30_{var}_f{k}.yaml"))
                cfg["experiment"]["name"] = f"{tag}_{var}_f{k}"
                cfg["experiment"]["text_descriptions"] = dict(desc)
                with open(ROOT / "configs" / f"{tag}_{var}_f{k}.yaml", "w") as f:
                    f.write(HEADER.format(var=var, k=k, classes=" / ".join(desc)))
                    yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
                print(cfg["experiment"]["name"])
