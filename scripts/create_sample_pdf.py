"""Generate realistic multi-page sample business PDFs for testing DocuPilot."""

from __future__ import annotations

from pathlib import Path
import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"


def _write_pdf(output_path: Path, pages: list[str]) -> None:
    doc = pymupdf.open()
    try:
        for text in pages:
            page = doc.new_page()
            rect = pymupdf.Rect(54, 54, 540, 770)
            page.insert_textbox(rect, text, fontsize=11)
        doc.save(output_path)
    finally:
        doc.close()


def main() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    handbook_pages = [
        (
            "ACME GLOBAL CORPORATION - EMPLOYEE HANDBOOK (2026 EDITION)\n\n"
            "Effective Date: January 1, 2026\n"
            "Prepared by: Human Resources Department (hr@acmeglobal.example)\n\n"
            "1. Welcome & Work Hours\n"
            "Standard core business hours are Monday through Friday, 9:00 AM to 5:30 PM local time. "
            "Full-time employees are eligible for hybrid remote work up to 2 days per week with manager approval."
        ),
        (
            "2. Company Leave Policy\n\n"
            "Annual Paid Time Off (PTO): Full-time employees accrue 20 days of paid annual leave per calendar year, "
            "increasing to 25 days after 5 years of continuous service.\n\n"
            "Sick Leave: Employees receive 10 paid sick days annually.\n\n"
            "Parental Leave: Eligible employees receive 16 weeks of 100% paid parental leave following birth or adoption.\n\n"
            "Expense Reimbursement: Approved business travel expenses up to $2,500 per trip are reimbursed within 14 business days."
        ),
        (
            "3. Confidentiality & Offboarding\n\n"
            "Employees must protect proprietary company and customer data during and after employment. "
            "Resigning employees are asked to provide at least 2 weeks written notice to their direct manager and HR."
        ),
    ]

    contract_pages = [
        (
            "MASTER VENDOR SERVICES AGREEMENT\n\n"
            "Contract ID: MSA-2026-0419\n"
            "Effective Date: February 15, 2026\n"
            "Client: Acme Global Corporation\n"
            "Vendor: CloudNova Analytics LLC\n\n"
            "1. Scope of Services\n"
            "Vendor shall provide enterprise document analytics software, onboarding training, and 99.9% uptime SLA support."
        ),
        (
            "2. Fees and Payment Terms\n\n"
            "Annual Platform Fee: $24,000 USD billed annually in advance.\n"
            "Implementation Fee: One-time fee of $3,500 USD.\n"
            "Payment Terms: All undisputed invoices are payable Net 30 days from invoice receipt. "
            "Overdue balances accrue interest at 1.5% per month.\n\n"
            "3. Term and Termination Clause\n"
            "The initial contract term is 12 months from the Effective Date, renewing annually unless either party "
            "delivers written non-renewal notice at least 60 days prior to the renewal date. "
            "Either party may terminate for material breach if uncured after 30 days written notice."
        ),
    ]

    handbook_path = SAMPLES_DIR / "Acme_Employee_Handbook_2026.pdf"
    contract_path = SAMPLES_DIR / "CloudNova_Vendor_Contract_2026.pdf"

    _write_pdf(handbook_path, handbook_pages)
    _write_pdf(contract_path, contract_pages)

    print(f"Created sample PDFs in {SAMPLES_DIR}:")
    print(f" - {handbook_path.name}")
    print(f" - {contract_path.name}")


if __name__ == "__main__":
    main()
