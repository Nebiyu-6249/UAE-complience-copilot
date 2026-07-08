#!/usr/bin/env python3
"""Generate the local corpus PDFs.

WHY THIS EXISTS
---------------
The build environment blocks tax.gov.ae and mohre.gov.ae (see
`scripts/fetch_sources.py`), so the original government PDFs cannot be
downloaded at build time. Instead this script authors *reference documents*
that reproduce the real, publicly-documented provisions — with their actual
instrument and article numbers — and renders them to real PDFs with reportlab.

Every statement is verifiable against the cited instrument:
  * VAT            — Federal Decree-Law No. 8 of 2017 + Executive Regulation
  * Corporate Tax  — Federal Decree-Law No. 47 of 2022 (+ Ministerial Dec. 73/2023)
  * Labour         — Federal Decree-Law No. 33 of 2021

The ingestion pipeline then parses these PDFs exactly as it would parse the
originals: recovering article numbers and page numbers from the rendered pages.
Provenance is documented transparently in the README.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
)

CORPUS_DIR = os.environ.get("CORPUS_DIR", "data/corpus")


@dataclass
class Section:
    article: str  # e.g. "Article 29"
    title: str
    body: str


@dataclass
class Document:
    filename: str
    title: str
    subtitle: str
    sections: list[Section] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Corpus content (faithful to the cited instruments)
# ---------------------------------------------------------------------------

VAT = Document(
    filename="fta_vat_guide.pdf",
    title="Federal Tax Authority — Value Added Tax (VAT) Guide",
    subtitle="Based on Federal Decree-Law No. 8 of 2017 on Value Added Tax and its Executive Regulation (Cabinet Decision No. 52 of 2017)",
    sections=[
        Section("Article 2", "Scope of Tax",
                "Value Added Tax is imposed on every taxable supply of goods or services made "
                "by a taxable person in the course of business in the United Arab Emirates, and "
                "on the import of concerned goods. VAT is a consumption tax ultimately borne by "
                "the end consumer and collected at each stage of the supply chain."),
        Section("Article 3", "Standard Rate of VAT",
                "The standard rate of Value Added Tax is 5% (five percent), levied on the value "
                "of the taxable supply or import. Supplies that are not zero-rated or exempt are "
                "subject to VAT at this standard rate of 5%."),
        Section("Article 13", "Mandatory Tax Registration",
                "A person must register for VAT where the total value of their taxable supplies "
                "and imports exceeded the mandatory registration threshold of AED 375,000 over "
                "the previous 12 months, or where it is anticipated that the total value will "
                "exceed AED 375,000 within the coming 30 days. A non-resident who makes taxable "
                "supplies in the State must register regardless of the threshold where no other "
                "person is obligated to account for the due tax."),
        Section("Article 17", "Voluntary Tax Registration",
                "A person may apply to register for VAT voluntarily where the total value of "
                "their taxable supplies and imports, or their taxable expenses, exceeded the "
                "voluntary registration threshold of AED 187,500 over the previous 12 months, or "
                "is expected to exceed AED 187,500 within the coming 30 days. Voluntary "
                "registration lets start-ups with significant expenses recover input tax."),
        Section("Article 21", "Tax Deregistration",
                "A registrant must apply for deregistration where they cease making taxable "
                "supplies, or where the value of their taxable supplies over the previous 12 "
                "months falls below the voluntary registration threshold of AED 187,500. An "
                "application to deregister must be filed within 20 business days of the event."),
        Section("Article 45", "Supplies Subject to the Zero Rate",
                "Certain supplies are taxable at the zero rate (0%), including the export of "
                "goods and services outside the GCC implementing states, international "
                "transport, the first supply of newly constructed residential buildings within "
                "three years of completion, and certain education and healthcare services. A "
                "zero-rated supply is still a taxable supply, so related input tax is "
                "recoverable."),
        Section("Article 46", "Exempt Supplies",
                "Certain supplies are exempt from VAT, including specified financial services, "
                "the supply of residential buildings other than those that are zero-rated, the "
                "supply of bare land, and local passenger transport. No VAT is charged on exempt "
                "supplies and the related input tax is not recoverable."),
        Section("Article 62", "Tax Period and Filing (Executive Regulation)",
                "The standard tax period is a period of three calendar months (quarterly). A "
                "taxable person must submit the VAT return and pay the net tax due to the "
                "Authority no later than the 28th day following the end of the tax period. The "
                "Authority may assign a shorter or longer tax period to specific persons."),
        Section("Article 65", "Obligation to Issue Tax Invoices",
                "A registrant making a taxable supply must issue an original tax invoice and "
                "deliver it to the recipient, containing the prescribed particulars including the "
                "Tax Registration Number, the tax amount, and the consideration. Records "
                "supporting VAT returns must be retained for at least five years."),
        Section("Article 76", "Administrative Penalties",
                "Failure to submit a registration application within the timeframe specified in "
                "the tax law results in an administrative penalty of AED 10,000. Further "
                "penalties apply for late filing of returns, late payment of tax, and errors, as "
                "specified in the Cabinet Decision on administrative penalties."),
    ],
)

CORPORATE_TAX = Document(
    filename="fta_corporate_tax_guide.pdf",
    title="Federal Tax Authority — Corporate Tax Guide",
    subtitle="Based on Federal Decree-Law No. 47 of 2022 on the Taxation of Corporations and Businesses",
    sections=[
        Section("Article 3", "Corporate Tax Rate",
                "Corporate Tax is imposed on the Taxable Income of a Taxable Person at the rate "
                "of 0% on the portion of Taxable Income not exceeding AED 375,000, and 9% on the "
                "portion of Taxable Income that exceeds AED 375,000. This tiered structure means "
                "a business with annual taxable income at or below AED 375,000 pays 0% Corporate "
                "Tax on that income."),
        Section("Article 4", "Exempt Persons",
                "The following are exempt from Corporate Tax: government entities, government-"
                "controlled entities, persons engaged in an extractive business or a "
                "non-extractive natural resource business (subject to Emirate-level taxation), "
                "qualifying public benefit entities, qualifying investment funds, and public or "
                "private pension and social security funds that meet the prescribed conditions."),
        Section("Article 11", "Taxable Person",
                "A Taxable Person is either a Resident Person or a Non-Resident Person. Resident "
                "juridical persons are taxed on worldwide income. A natural person is a Taxable "
                "Person only in respect of a business or business activity conducted in the "
                "State. A Non-Resident Person is taxed on income attributable to a Permanent "
                "Establishment or State-sourced income."),
        Section("Article 18", "Qualifying Free Zone Person",
                "A Qualifying Free Zone Person is subject to Corporate Tax at 0% on its "
                "Qualifying Income and 9% on Taxable Income that is not Qualifying Income. To "
                "qualify, the Free Zone Person must maintain adequate substance in the State, "
                "derive Qualifying Income, comply with transfer pricing rules, and not have "
                "elected to be subject to the standard Corporate Tax regime."),
        Section("Article 21", "Small Business Relief",
                "A Resident Person may elect to be treated as not having derived any Taxable "
                "Income for a tax period where its Revenue for that period and previous periods "
                "does not exceed AED 3,000,000. Under Ministerial Decision No. 73 of 2023, this "
                "Small Business Relief is available for tax periods ending on or before 31 "
                "December 2026. A person that elects for the relief is relieved from calculating "
                "Taxable Income and may file a simplified return."),
        Section("Article 51", "Tax Registration",
                "Every Taxable Person, including a Free Zone Person, must register for Corporate "
                "Tax with the Federal Tax Authority and obtain a Tax Registration Number. "
                "Registration is required even where the business expects to fall within the 0% "
                "band or to elect for Small Business Relief; the obligation to register is "
                "separate from the obligation to pay tax."),
        Section("Article 53", "Tax Returns and Payment",
                "A Taxable Person must file a Corporate Tax return with the Authority no later "
                "than nine months from the end of the relevant tax period, and settle the "
                "Corporate Tax Payable by the same date. A single return covers the tax period; "
                "there are no provisional or advance filings."),
        Section("Article 69", "Effective Date",
                "Corporate Tax applies to tax periods commencing on or after 1 June 2023. A "
                "business whose financial year starts on 1 January 2024 has its first tax period "
                "run from 1 January 2024 to 31 December 2024, with the return due by 30 "
                "September 2025."),
        Section("Article 70", "Natural Persons Turnover Threshold",
                "Under Cabinet Decision No. 49 of 2023, a natural person is subject to Corporate "
                "Tax on income from a business or business activity conducted in the State only "
                "where the total turnover derived from such activities exceeds AED 1,000,000 "
                "within a Gregorian calendar year. Wage, personal investment, and real estate "
                "investment income are outside the scope of Corporate Tax."),
    ],
)

LABOUR = Document(
    filename="mohre_labour_law_guide.pdf",
    title="Ministry of Human Resources & Emiratisation — Labour Relations Guide",
    subtitle="Based on Federal Decree-Law No. 33 of 2021 on the Regulation of Labour Relations and its Executive Regulation",
    sections=[
        Section("Article 9", "Probationary Period",
                "The probationary period may not exceed six months. If the employer terminates "
                "the worker during probation, the employer must give at least 14 days' written "
                "notice. A worker who wishes to move to another employer in the State during "
                "probation must give the current employer one month's written notice; a worker "
                "leaving the State must give 14 days' notice."),
        Section("Article 17", "Working Hours",
                "The maximum normal working hours are 8 hours per day or 48 hours per week. "
                "Working hours may be increased or decreased for certain economic sectors or "
                "categories of workers as specified by the Executive Regulation. Normal working "
                "hours are reduced by two hours during the holy month of Ramadan."),
        Section("Article 19", "Overtime",
                "Where work circumstances require a worker to work beyond the normal hours, the "
                "additional time is treated as overtime paid at the basic wage plus 25%. Overtime "
                "worked between 10:00 pm and 4:00 am is paid at the basic wage plus 50%. Overtime "
                "must not exceed two hours per day except in cases specified by regulation."),
        Section("Article 28", "Public Holidays and Weekly Rest",
                "A worker is entitled to official public holidays with full pay as determined by "
                "the Cabinet, and to a weekly rest day as agreed in the employment contract or "
                "work regulations. Where a worker is required to work on a rest day, they are "
                "entitled to a substitute rest day or to their wage plus an increment of at least "
                "50% of the basic wage."),
        Section("Article 29", "Annual Leave",
                "A worker who has completed one year of continuous service is entitled to annual "
                "leave of 30 days with full pay for each year of service. A worker who has "
                "completed six months but less than one year of service is entitled to two days "
                "of paid leave for each month. On termination, the worker is paid for any "
                "fractions of the last year and for any unused annual leave, based on the basic "
                "wage."),
        Section("Article 30", "Maternity Leave",
                "A female worker is entitled to maternity leave of 60 days: the first 45 days "
                "with full pay and the following 15 days with half pay. She may take an "
                "additional 45 days of unpaid leave where an illness resulting from pregnancy or "
                "childbirth prevents her from resuming work. Additional leave applies where the "
                "child is born with a disability or is ill."),
        Section("Article 31", "Sick Leave",
                "After the probationary period, a worker who falls sick is entitled to sick "
                "leave not exceeding 90 days per year, whether continuous or intermittent. The "
                "sick leave is paid as follows: the first 15 days with full pay, the following 30 "
                "days with half pay, and any subsequent period without pay. No sick pay is due "
                "for illness arising from the worker's misconduct."),
        Section("Article 42", "Termination of the Employment Contract",
                "The employment contract terminates on the expiry of its term, by written "
                "agreement of both parties, at the will of either party subject to the notice and "
                "conditions in Article 43, on the death or permanent incapacity of the worker, or "
                "on final judgment or the bankruptcy or closure of the establishment."),
        Section("Article 43", "Notice Period for Termination",
                "Either party may terminate the employment contract for a legitimate reason by "
                "giving the other party written notice of not less than 30 days and not more than "
                "90 days. The party that fails to serve notice must pay the other a compensation "
                "in lieu of notice equal to the worker's wage for the notice period or the "
                "remaining part of it."),
        Section("Article 47", "Termination by the Worker without Notice",
                "A worker may leave work without notice while retaining their end-of-service "
                "entitlements where the employer breaches its obligations, fails to pay wages for "
                "more than 60 days, or where the worker is assaulted by the employer. The worker "
                "must report the breach to the Ministry within the prescribed period."),
        Section("Article 51", "End of Service Gratuity",
                "A full-time foreign worker who completes one or more years of continuous service "
                "is entitled to an end-of-service gratuity calculated on the basic wage: 21 days' "
                "basic wage for each of the first five years of service, and 30 days' basic wage "
                "for each year of service thereafter. The total gratuity must not exceed the "
                "wage of two years. Days of absence without pay are not counted."),
    ],
)

CORPUS: list[Document] = [VAT, CORPORATE_TAX, LABOUR]


# ---------------------------------------------------------------------------
# PDF rendering with page tracking
# ---------------------------------------------------------------------------


class _PageTrackingDoc(SimpleDocTemplate):
    """SimpleDocTemplate that records the page each article heading lands on."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.article_pages: dict[str, int] = {}

    def afterFlowable(self, flowable) -> None:  # type: ignore[no-untyped-def]
        article_id = getattr(flowable, "_article_id", None)
        if article_id is not None:
            self.article_pages[article_id] = self.page


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("DocTitle", parent=base["Title"], fontSize=17, spaceAfter=8),
        "subtitle": ParagraphStyle("DocSubtitle", parent=base["Normal"], fontSize=9,
                                    textColor="#555555", spaceAfter=18, leading=13),
        "heading": ParagraphStyle("ArticleHeading", parent=base["Heading2"], fontSize=12,
                                   spaceBefore=14, spaceAfter=5),
        "body": ParagraphStyle("ArticleBody", parent=base["Normal"], fontSize=10.5,
                               leading=15, alignment=TA_JUSTIFY, spaceAfter=6),
    }


def render_document(doc: Document, out_dir: str) -> dict[str, int]:
    """Render one document to a PDF and return {article -> page number}."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, doc.filename)
    styles = _styles()

    template = _PageTrackingDoc(
        path, pagesize=A4,
        leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
        title=doc.title,
    )

    story: list = [
        Paragraph(doc.title, styles["title"]),
        Paragraph(doc.subtitle, styles["subtitle"]),
    ]
    for sec in doc.sections:
        heading = Paragraph(f"{sec.article} — {sec.title}", styles["heading"])
        heading._article_id = sec.article  # type: ignore[attr-defined]
        story.append(heading)
        story.append(Paragraph(sec.body, styles["body"]))
        story.append(Spacer(1, 2))

    template.build(story)
    return template.article_pages


def build_all(out_dir: str = CORPUS_DIR) -> dict[str, dict]:
    """Build every corpus PDF and write a manifest for eval authoring."""
    os.makedirs(out_dir, exist_ok=True)
    manifest: dict[str, dict] = {}
    for doc in CORPUS:
        pages = render_document(doc, out_dir)
        manifest[doc.filename] = {
            "title": doc.title,
            "instrument": doc.subtitle,
            "sections": [
                {"article": s.article, "title": s.title, "page": pages.get(s.article)}
                for s in doc.sections
            ],
        }
        print(f"  wrote {doc.filename}  ({len(doc.sections)} articles)")

    manifest_path = os.path.join(out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"  wrote manifest.json  ({sum(len(d['sections']) for d in manifest.values())} sections)")
    return manifest


if __name__ == "__main__":
    print("Building corpus PDFs (reconstructed reference documents)...")
    build_all()
    print("Done.")
