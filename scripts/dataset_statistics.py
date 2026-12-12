import json
from pathlib import Path
from collections import Counter

ROOT = Path("data/raw/bdd100k")

image_names = {
    p.name for p in (ROOT / "images").rglob("*.jpg")
}

for split in ["train", "val"]:
    files = list(ROOT.rglob(
        f"bdd100k_labels_images_{split}.json"
    ))

    if not files:
        print(f"Missing labels: {split}")
        continue

    with open(files[0], encoding="utf-8") as f:
        records = json.load(f)

    classes = Counter()
    images_per_class = Counter()
    weather = Counter()
    timeofday = Counter()
    scene = Counter()

    matched = 0

    for item in records:
        if item["name"] not in image_names:
            continue

        matched += 1
        attrs = item.get("attributes", {})

        weather[attrs.get("weather", "unknown")] += 1
        timeofday[attrs.get("timeofday", "unknown")] += 1
        scene[attrs.get("scene", "unknown")] += 1

        labels = item.get("labels", [])
        categories = [
            obj["category"]
            for obj in labels
            if "box2d" in obj
        ]

        classes.update(categories)
        images_per_class.update(set(categories))

    print(f"\n===== {split.upper()} =====")
    print("Total JSON records:", len(records))
    print("Matched images:", matched)
    print("Total bounding boxes:", sum(classes.values()))
    print("Taxonomy:", list(classes.keys()))

    for title, counts in [
        ("Class distribution", classes),
        ("Images per class", images_per_class),
        ("Weather", weather),
        ("Time of day", timeofday),
        ("Scene", scene)
    ]:
        print(f"\n--- {title} ---")
        for name, count in counts.most_common():
            print(f"{name}: {count}")