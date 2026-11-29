"""Render retained vendor SDK notices without changing their licence text."""

import argparse
import json
import re
from pathlib import Path

from verify_assembled_release import checked


def verify_license_texts(tag_text, json_document):
    extracted = dict(re.findall(r"LicenseID: (\S+)\s+ExtractedText: <text>(.*?)</text>", tag_text, re.S))
    expected = {r["licenseId"]: r["extractedText"] for r in json_document["hasExtractedLicensingInfos"]}
    if extracted != expected:
        raise ValueError("Tag-value and JSON licence text differ")


def render(review_root, output):
    if output.exists():
        raise ValueError("Use a new notice output")
    review = json.loads((review_root / "review.json").read_text())
    lines = [
        "# Qt SDK component notices",
        "",
        "Vendor attribution for the verified Qt DLL/SDK correspondence. Full sources and",
        "individual licence texts remain in the surrounding release review package.",
        "A source/build-tool record does not by itself mean that executable ships.",
        "",
        "This software is based in part on the work of the FreeType Team.",
        "This software is based in part on the work of the Independent JPEG Group.",
        "",
    ]
    for entry in review["sboms"]:
        bom = json.loads(checked(review_root, entry).read_text())
        lines.extend(["## " + entry["module"], ""])
        for package in entry["selected_packages"]:
            lines.extend(
                [
                    "### " + package["name"],
                    "",
                    package.get("copyrightText", "NOASSERTION"),
                    "",
                    "Vendor licence expression: " + package.get("licenseConcluded", "NOASSERTION"),
                    "",
                ]
            )
        for license_info in bom.get("hasExtractedLicensingInfos", []):
            lines.extend(["### " + license_info["licenseId"], "", license_info["extractedText"], ""])
    extra = review["chromium_pdf_sbom"]
    paths = [checked(review_root, item) for item in extra["files"]]
    tag = next(p for p in paths if p.suffix == ".spdx")
    js = next(p for p in paths if p.suffix == ".json")
    bom = json.loads(js.read_text(encoding="utf-8"))
    verify_license_texts(tag.read_text(encoding="utf-8"), bom)
    lines.extend(["## Chromium / PDF", ""])
    for license_info in bom["hasExtractedLicensingInfos"]:
        lines.extend(["### " + license_info["licenseId"], "", license_info["extractedText"], ""])
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Rendered {output.stat().st_size} bytes; Chromium tag-value/JSON licence texts match")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    render(args.review_root, args.output)
