"""Build anonymized tariff and declaration datasets from user supplied sources.

The included declaration codes are transcribed as declared in the source forms.
They are not treated as adjudicated legal classifications.
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import pdfplumber
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
CODE_LINE = re.compile(r"^\s*(\d{4})\.(\d{2})\.(\d{2})\s*(.*)$")
HEADING = re.compile(r"^\s*(?:\[?\d{2}\.\d{2}\]?\s|SECTION\s|CHAPTER\s)", re.I)
NOISE = re.compile(r"^(?:H\.S\. Code|Heading Description|Tariff No\.|Quantity|COMMON EXTERNAL TARIFF|\d{1,4}\s+COMMON EXTERNAL TARIFF|Rate$)", re.I)


def clean_fragments(parts: list[str]) -> str:
    cleaned: list[str] = []
    for part in parts:
        part = part.strip()
        if not part or NOISE.match(part):
            continue
        # Remove the unit and percentage columns when they occur at the row end.
        part = re.sub(r"\s+(?:kg|u|m|l|1000\s*u|1000\s*kg)\s+\d+(?:\.\d+)?%\s*$", "", part, flags=re.I)
        # The dash prefix denotes tariff nesting, not part of the description.
        part = re.sub(r"^[-\u2013\u2014\s]+", "", part)
        part = re.sub(r"\s+", " ", part).strip(" ;")
        if part and not NOISE.match(part):
            cleaned.append(part)
    return " ".join(cleaned).strip()


def extract_tariff(pdf_path: Path) -> list[dict[str, str]]:
    reader = PdfReader(str(pdf_path))
    rows: dict[str, list[str]] = {}
    current_code: str | None = None
    current_parts: list[str] = []

    def flush() -> None:
        nonlocal current_code, current_parts
        if current_code:
            description = clean_fragments(current_parts)
            if description:
                rows.setdefault(current_code, []).append(description)
        current_code, current_parts = None, []

    # The base EAC CET 2022 tariff tables end before the later legal notices
    # and amendment tables at the back of the supplied volume.
    for page_number, page in enumerate(reader.pages[:563], start=1):
        if page_number < 14:
            continue
        text = page.extract_text() or ""
        for raw in text.splitlines():
            line = raw.strip()
            match = CODE_LINE.match(line)
            if match:
                flush()
                current_code = "".join(match.groups()[:3])
                current_parts = [match.group(4)]
                continue
            if current_code and HEADING.match(line):
                flush()
                continue
            if current_code and not NOISE.match(line):
                current_parts.append(line)
    flush()

    result = []
    for code, descriptions in rows.items():
        description = max(descriptions, key=len)
        result.append({
            "code": code,
            "description": description,
            "chapter": code[:2],
            "heading": code[:4],
            "source": "EAC CET 2022 base tariff tables",
        })
    # Apply tariff-line structure and description updates printed in the
    # supplied June 2025 consolidated volume (legal notices 2023-2025).
    current = {row["code"]: row for row in result}
    deleted = {
        "48211010", "48211090", "48041910", "48041990", "48115910", "48115990",
        "25010000", "84238910", "84238990", "87038000", "19012010", "19012090",
        "85234200", "73110000", "76130000", "87034000", "87035000", "87036000",
        "87037000",
    }
    for code in deleted:
        current.pop(code, None)
    amendments = {
        "48211000": "Printed",
        "48219000": "Other",
        "48041100": "Unbleached",
        "48041900": "Other",
        "48042100": "Unbleached",
        "48115100": "Bleached, weighing more than 150 g/m2",
        "48115900": "Other",
        "48116010": "Unprinted",
        "25010010": "Raw salt",
        "25010020": "Sea water",
        "25010090": "Other",
        "21069010": "Specially prepared for infants and young children",
        "21069020": "Preparations of a kind used in manufacturing of beverages and food",
        "21069030": "Food supplements",
        "21069040": "Mineral premix used in fortification",
        "21069090": "Other",
        "76129010": "Aerosol cans",
        "76129020": "Cans for beverages and food",
        "76129090": "Other",
        "84238200": "Having a maximum weighing capacity exceeding 30 kg but not exceeding 5,000 kg",
        "84238900": "Other",
        "84239000": "Weighing machine weights of all kinds; parts of weighing machinery",
        "87038010": "Unassembled electric vehicles",
        "87038090": "Other electric vehicles",
        "17019910": "White refined sugar (for industrial use)",
        "17019920": "Other sugar (for industrial use)",
        "17019990": "Other",
        "19012000": "Mixes and doughs for the preparation of bakers' wares of heading 19.05",
        "85232110": "Magnetic media, cards incorporating a magnetic stripe, unrecorded",
        "85232190": "Magnetic media, cards incorporating a magnetic stripe, recorded",
        "85232910": "Other magnetic media, unrecorded",
        "85232920": "Other magnetic media, recorded with software",
        "85232990": "Other magnetic media",
        "85234100": "Optical media, unrecorded",
        "85234910": "Optical media, recorded with software",
        "85234900": "Other optical media",
        "85235100": "Solid-state non-volatile storage devices",
        "85235200": "Smart cards",
        "85235910": "Other semiconductor media, recorded with software",
        "85235990": "Other semiconductor media",
        "85238010": "Other media, recorded with software",
        "85238090": "Other media",
        "87034010": "Other hybrid vehicles with spark-ignition engine, unassembled",
        "87034090": "Other hybrid vehicles with spark-ignition engine",
        "87035010": "Other hybrid vehicles with compression-ignition engine, unassembled",
        "87035090": "Other hybrid vehicles with compression-ignition engine",
        "87036010": "Plug-in hybrid vehicles with spark-ignition engine, unassembled",
        "87036090": "Plug-in hybrid vehicles with spark-ignition engine",
        "87037010": "Plug-in hybrid vehicles with compression-ignition engine, unassembled",
        "87037090": "Plug-in hybrid vehicles with compression-ignition engine",
        "73110010": "Liquefied petroleum gas cylinders",
        "73110090": "Other containers for compressed or liquified gas, of iron or steel",
        "76130010": "Liquefied petroleum gas cylinders",
        "76130090": "Other aluminium containers for compressed or liquified gas",
    }
    for code, description in amendments.items():
        current[code] = {
            "code": code,
            "description": description,
            "chapter": code[:2],
            "heading": code[:4],
            "source": "EAC CET 2022 base with structural updates through June 2025",
        }
    for code, description in {
        "73102920": "Cans for beverages and food",
        "96121010": "Reels of a width of 900 mm or more",
        "96121090": "Reels of a width of less than 900 mm",
    }.items():
        if code in current:
            current[code]["description"] = description
            current[code]["source"] = "EAC CET 2022 base with description update through June 2025"
    return sorted(current.values(), key=lambda row: row["code"])


def extract_declared_examples(paths: list[Path]) -> list[dict[str, str]]:
    # Item labels and declared codes only. Names, addresses, invoice amounts,
    # container numbers, and customer identifiers are intentionally excluded.
    item_code = re.compile(
        r"(?:and\.?\s+)?marks\s*&\s*no\s+(?:STC\s+)?(.+?)\s+\d+\s+No\s+(\d{8})\s+000\b",
        re.I,
    )
    records: list[dict[str, str]] = []
    for source_number, pdf_path in enumerate(paths, start=1):
        with pdfplumber.open(str(pdf_path)) as reader:
            for page in reader.pages:
                for line in (page.extract_text() or "").splitlines():
                    match = item_code.search(line.strip())
                    if not match:
                        continue
                    description = re.sub(r"\s+", " ", match.group(1)).strip(" .,:;_-")
                    if not description:
                        continue
                    records.append({
                        "description": description,
                        "declared_code": match.group(2),
                        "label_status": "historically declared; not independently verified",
                        "source_document": f"declaration_source_{source_number}",
                    })
    return records


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        raise ValueError(f"No rows extracted for {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tariff-pdf", type=Path, required=True)
    parser.add_argument("--declaration-pdf", type=Path, action="append", required=True)
    args = parser.parse_args()
    tariff = extract_tariff(args.tariff_pdf)
    examples = extract_declared_examples(args.declaration_pdf)
    write_csv(ROOT / "data" / "eac_cet_2025_catalog.csv", tariff)
    write_csv(ROOT / "data" / "declared_examples.csv", examples)
    print(f"Tariff entries: {len(tariff):,}; unique tariff codes: {len({r['code'] for r in tariff}):,}")
    print(f"Anonymized declaration lines: {len(examples):,}")
    print("Codes are retained as historical declared values, not verified truth labels.")


if __name__ == "__main__":
    main()
