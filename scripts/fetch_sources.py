#!/usr/bin/env python3
"""Download the original government source PDFs.

PROVENANCE / TRANSPARENCY
-------------------------
This project's corpus is built from three UAE compliance instruments:
  * VAT           — Federal Decree-Law No. 8 of 2017 + Executive Regulation
  * Corporate Tax — Federal Decree-Law No. 47 of 2022 (+ Ministerial Dec. 73/2023)
  * Labour        — Federal Decree-Law No. 33 of 2021

This script fetches the official PDFs from tax.gov.ae / mohre.gov.ae into
`data/sources/`. It is provided for reproducibility and to document exactly
where the corpus content comes from.

Note: the environment this repository was built in blocks outbound access to
tax.gov.ae and mohre.gov.ae (network policy), so the PDFs could not be fetched
at build time. `scripts/build_corpus.py` therefore generates faithful
*reconstructed* reference documents that reproduce the same provisions with
their real article numbers — see the README "Corpus & provenance" section. When
you run this on a machine with network access, it downloads the originals; you
can then point ingestion at `data/sources/` instead.
"""

from __future__ import annotations

import os
import sys

import httpx

# Official landing pages / document endpoints (subject to change by the issuers).
SOURCES = [
    {
        "name": "FTA VAT — Federal Decree-Law No. 8 of 2017",
        "url": "https://tax.gov.ae/Datafolder/Files/Legislation/Federal%20Decree-Law%20No.%208%20of%202017%20on%20VAT.pdf",
        "filename": "fta_vat_law.pdf",
    },
    {
        "name": "FTA Corporate Tax — Federal Decree-Law No. 47 of 2022",
        "url": "https://tax.gov.ae/Datafolder/Files/Legislation/Federal%20Decree-Law%20No.%2047%20of%202022.pdf",
        "filename": "fta_corporate_tax_law.pdf",
    },
    {
        "name": "MOHRE Labour Relations — Federal Decree-Law No. 33 of 2021",
        "url": "https://www.mohre.gov.ae/en/laws-and-regulations.aspx",
        "filename": "mohre_labour_law.pdf",
    },
]

OUT_DIR = os.environ.get("SOURCES_DIR", "data/sources")


def main() -> int:
    os.makedirs(OUT_DIR, exist_ok=True)
    ok, failed = 0, 0
    for src in SOURCES:
        target = os.path.join(OUT_DIR, src["filename"])
        print(f"Fetching {src['name']}")
        print(f"  {src['url']}")
        try:
            with httpx.Client(timeout=30, follow_redirects=True) as client:
                resp = client.get(src["url"])
                resp.raise_for_status()
            with open(target, "wb") as f:
                f.write(resp.content)
            print(f"  -> saved {target} ({len(resp.content)} bytes)\n")
            ok += 1
        except Exception as exc:  # network blocked / URL moved
            print(f"  -> FAILED: {exc}")
            print("  -> The build sandbox blocks government domains; see the README")
            print("     'Corpus & provenance' section. Falls back to build_corpus.py.\n")
            failed += 1

    print(f"Done: {ok} downloaded, {failed} failed.")
    if failed and not ok:
        print("No originals fetched — run `python scripts/build_corpus.py` to use "
              "the reconstructed reference documents instead.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
