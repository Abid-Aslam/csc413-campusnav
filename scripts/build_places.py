"""Download named places near IoBM from OpenStreetMap to data/places.csv.

    python scripts/build_places.py
Map data (c) OpenStreetMap contributors, ODbL 1.0.
"""
import csv
import json
import urllib.parse
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
BOX = "24.7865,67.0875,24.8385,67.1460"
KINDS = {"amenity": "university|college|school|hospital|fuel|bank|marketplace|police|place_of_worship",
         "shop": "mall|supermarket", "leisure": "park|stadium", "office": "educational_institution"}


def main():
    parts = "".join(f'nwr["{k}"~"^({v})$"]["name"]({BOX});' for k, v in KINDS.items())
    query = f"[out:json][timeout:50];({parts});out center tags;"
    request = urllib.request.Request(
        "https://overpass-api.de/api/interpreter",
        urllib.parse.urlencode({"data": query}).encode(),
        {"User-Agent": "campus-route-finder-student"})
    found = {}
    for item in json.load(urllib.request.urlopen(request, timeout=60))["elements"]:
        tags, spot = item["tags"], item.get("center", item)
        name = (tags.get("name:en") or tags["name"]).strip()
        kind = next(tags[k] for k in KINDS if k in tags)
        if name.isascii():      # the drop-down is sorted in English
            found.setdefault(name, (round(spot["lat"], 6), round(spot["lon"], 6), kind))
    with open(DATA / "places.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "lat", "lon", "kind"])
        w.writerows((n, *found[n]) for n in sorted(found, key=str.lower))
    print(len(found), "places")


if __name__ == "__main__":
    main()
