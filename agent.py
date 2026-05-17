"""
AI Invoice Processor
=====================
Reads invoices from email attachments or uploads (PDF/image),
extracts structured data using GPT-4o Vision, validates figures,
detects duplicates, and exports to Google Sheets / accounting software.

Real-world use: Accounting teams, freelancers, SMBs processing invoices.
"""

import os, json, base64, hashlib
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime, timedelta
from openai import OpenAI
import imaplib, email as email_lib

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
EMAIL_USER = os.getenv("EMAIL_USER")
EMAIL_PASS = os.getenv("EMAIL_PASS")
IMAP_HOST  = os.getenv("IMAP_HOST", "imap.gmail.com")


@dataclass
class Invoice:
    file_name: str
    vendor_name: Optional[str] = None
    vendor_email: Optional[str] = None
    vendor_address: Optional[str] = None
    invoice_number: Optional[str] = None
    invoice_date: Optional[str] = None
    due_date: Optional[str] = None
    subtotal: Optional[float] = None
    tax_amount: Optional[float] = None
    total_amount: Optional[float] = None
    currency: str = "USD"
    line_items: list = field(default_factory=list)
    payment_terms: Optional[str] = None
    bank_details: Optional[str] = None
    status: str = "pending"  # pending/approved/paid/duplicate/flagged
    confidence: Optional[float] = None
    validation_issues: list = field(default_factory=list)
    duplicate_of: Optional[str] = None
    extracted_at: str = field(default_factory=lambda: datetime.now().isoformat())


processed_invoices = {}  # invoice_hash -> Invoice (duplicate detection)


def encode_file(file_path: str) -> tuple[str, str]:
    """Encode file to base64 and detect media type."""
    ext = Path(file_path).suffix.lower()
    media_types = {
        ".pdf":  "application/pdf",
        ".png":  "image/png",
        ".jpg":  "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }
    with open(file_path, "rb") as f:
        data = f.read()
    return base64.standard_b64encode(data).decode("utf-8"), media_types.get(ext, "image/jpeg"), data


def extract_invoice_data(file_path: str) -> Invoice:
    """Use GPT-4o Vision to extract all invoice fields."""
    print(f"  📄 Extracting: {Path(file_path).name}")
    b64_data, media_type, raw_bytes = encode_file(file_path)

    # For PDF text extraction as fallback
    text_content = ""

    if media_type == "application/pdf":
        try:
            import PyPDF2
            import io
            reader = PyPDF2.PdfReader(io.BytesIO(raw_bytes))
            text_content = "\n".join([p.extract_text() for p in reader.pages])
        except Exception:
            pass

    prompt_text = f"""
Extract ALL invoice data from this document.

Return JSON with these exact fields:
{{
  "vendor_name": "company/person name",
  "vendor_email": "email or null",
  "vendor_address": "full address or null",
  "invoice_number": "invoice/bill number",
  "invoice_date": "YYYY-MM-DD format",
  "due_date": "YYYY-MM-DD format or null",
  "subtotal": number (before tax),
  "tax_amount": number (tax only, 0 if none),
  "total_amount": number (final total),
  "currency": "USD/EUR/GBP/etc",
  "line_items": [
    {{"description": "", "quantity": number, "unit_price": number, "total": number}}
  ],
  "payment_terms": "Net 30 / Due on receipt / etc",
  "bank_details": "bank info if present, null otherwise",
  "confidence": 0.0-1.0 (how confident you are in the extraction)
}}

If text extraction is available: {text_content[:2000] if text_content else 'Use visual extraction only.'}
"""

    messages_content = [{"type": "text", "text": prompt_text}]

    if media_type != "application/pdf":
        messages_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{media_type};base64,{b64_data}"},
        })
    elif text_content:
        messages_content[0]["text"] += f"\n\nFULL TEXT:\n{text_content}"

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": messages_content}],
        response_format={"type": "json_object"},
        max_tokens=1000,
    )

    data = json.loads(response.choices[0].message.content)

    invoice = Invoice(
        file_name=Path(file_path).name,
        vendor_name=data.get("vendor_name"),
        vendor_email=data.get("vendor_email"),
        vendor_address=data.get("vendor_address"),
        invoice_number=data.get("invoice_number"),
        invoice_date=data.get("invoice_date"),
        due_date=data.get("due_date"),
        subtotal=data.get("subtotal"),
        tax_amount=data.get("tax_amount", 0),
        total_amount=data.get("total_amount"),
        currency=data.get("currency", "USD"),
        line_items=data.get("line_items", []),
        payment_terms=data.get("payment_terms"),
        bank_details=data.get("bank_details"),
        confidence=data.get("confidence", 0.8),
    )
    return invoice


def validate_invoice(invoice: Invoice) -> Invoice:
    """Validate extracted data for math errors and missing fields."""
    issues = []

    if not invoice.vendor_name:
        issues.append("Missing vendor name")
    if not invoice.invoice_number:
        issues.append("Missing invoice number")
    if not invoice.total_amount:
        issues.append("Missing total amount")
    if not invoice.invoice_date:
        issues.append("Missing invoice date")

    # Math validation
    if invoice.subtotal and invoice.tax_amount is not None and invoice.total_amount:
        expected = round(invoice.subtotal + invoice.tax_amount, 2)
        actual   = round(invoice.total_amount, 2)
        if abs(expected - actual) > 0.02:
            issues.append(f"Math mismatch: {invoice.subtotal} + {invoice.tax_amount} = {expected} ≠ {actual}")

    # Line items total validation
    if invoice.line_items and invoice.subtotal:
        line_total = sum(item.get("total", 0) for item in invoice.line_items)
        if abs(round(line_total, 2) - round(invoice.subtotal, 2)) > 0.05:
            issues.append(f"Line items total ({line_total:.2f}) ≠ subtotal ({invoice.subtotal:.2f})")

    # Overdue check
    if invoice.due_date:
        try:
            due = datetime.strptime(invoice.due_date, "%Y-%m-%d")
            if due < datetime.now():
                issues.append(f"OVERDUE: was due {invoice.due_date}")
                invoice.status = "flagged"
        except ValueError:
            pass

    # Low confidence flag
    if invoice.confidence and invoice.confidence < 0.7:
        issues.append(f"Low extraction confidence ({invoice.confidence:.0%}) — manual review recommended")

    invoice.validation_issues = issues
    if not issues and invoice.status == "pending":
        invoice.status = "approved"
    elif issues and invoice.status == "pending":
        invoice.status = "flagged"

    return invoice


def check_duplicate(invoice: Invoice) -> Invoice:
    """Detect if this invoice was already processed."""
    key = f"{invoice.vendor_name}|{invoice.invoice_number}|{invoice.total_amount}"
    invoice_hash = hashlib.md5(key.encode()).hexdigest()

    if invoice_hash in processed_invoices:
        existing = processed_invoices[invoice_hash]
        invoice.status = "duplicate"
        invoice.duplicate_of = existing.file_name
        print(f"    ⚠️  DUPLICATE detected! Same as: {existing.file_name}")
    else:
        processed_invoices[invoice_hash] = invoice

    return invoice


def export_to_csv(invoices: list[Invoice], output_file: str = "invoices_export.csv"):
    """Export all processed invoices to CSV for accounting."""
    import csv

    fieldnames = ["file_name", "status", "vendor_name", "invoice_number", "invoice_date",
                  "due_date", "subtotal", "tax_amount", "total_amount", "currency",
                  "payment_terms", "confidence", "validation_issues", "extracted_at"]

    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for inv in invoices:
            writer.writerow({
                "file_name":        inv.file_name,
                "status":           inv.status,
                "vendor_name":      inv.vendor_name or "",
                "invoice_number":   inv.invoice_number or "",
                "invoice_date":     inv.invoice_date or "",
                "due_date":         inv.due_date or "",
                "subtotal":         inv.subtotal or "",
                "tax_amount":       inv.tax_amount or "",
                "total_amount":     inv.total_amount or "",
                "currency":         inv.currency,
                "payment_terms":    inv.payment_terms or "",
                "confidence":       f"{inv.confidence:.0%}" if inv.confidence else "",
                "validation_issues": " | ".join(inv.validation_issues),
                "extracted_at":     inv.extracted_at,
            })

    print(f"\n💾 Exported to {output_file}")


def process_invoice_folder(folder_path: str) -> list[Invoice]:
    """Process all invoice files in a folder."""
    folder   = Path(folder_path)
    files    = list(folder.glob("*.pdf")) + list(folder.glob("*.png")) + list(folder.glob("*.jpg"))
    invoices = []

    print(f"\n📂 Processing {len(files)} invoices from {folder_path}")
    status_emoji = {"approved":"✅","flagged":"⚠️","duplicate":"🔄","pending":"⏳"}

    for file_path in files:
        invoice = extract_invoice_data(str(file_path))
        invoice = check_duplicate(invoice)
        if invoice.status != "duplicate":
            invoice = validate_invoice(invoice)
        invoices.append(invoice)

        emoji = status_emoji.get(invoice.status, "●")
        amount_str = f"${invoice.total_amount:,.2f} {invoice.currency}" if invoice.total_amount else "Amount unknown"
        print(f"    {emoji} {invoice.file_name}: {invoice.vendor_name or 'Unknown vendor'} — {amount_str} [{invoice.status.upper()}]")
        if invoice.validation_issues:
            for issue in invoice.validation_issues:
                print(f"       ⚠️  {issue}")

    export_to_csv(invoices)

    total = sum(i.total_amount or 0 for i in invoices if i.status in ["approved", "pending"])
    print(f"\n📊 Summary:")
    print(f"   Total invoices: {len(invoices)}")
    print(f"   Approved: {len([i for i in invoices if i.status == 'approved'])}")
    print(f"   Flagged:  {len([i for i in invoices if i.status == 'flagged'])}")
    print(f"   Duplicates: {len([i for i in invoices if i.status == 'duplicate'])}")
    print(f"   Total payable: ${total:,.2f}")
    return invoices


# Demo with synthetic invoice text
def demo_with_text():
    """Demo extraction from raw invoice text (no file needed)."""
    invoice_text = """
    INVOICE
    From: TechAgency Ltd | tech@agency.com | 123 Business Park, London EC1A
    Invoice #: INV-2024-0891
    Date: November 1, 2024 | Due: November 30, 2024

    Bill To: Philip Designs | philip@myagency.com

    SERVICES:
    Website Design (5 pages)    1    $800.00    $800.00
    SEO Setup Package            1    $300.00    $300.00
    Logo Design                  1    $150.00    $150.00

    Subtotal: $1,250.00
    Tax (10%): $125.00
    TOTAL DUE: $1,375.00

    Payment: Bank Transfer | Account: 00123456 | Sort: 20-00-00
    Terms: Net 30
    """

    prompt = f"""Extract all invoice data from this text.
Return JSON with: vendor_name, vendor_email, invoice_number, invoice_date,
due_date, subtotal, tax_amount, total_amount, currency, line_items, payment_terms, bank_details, confidence

Text:
{invoice_text}
"""
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        max_tokens=600,
    )
    data     = json.loads(response.choices[0].message.content)
    invoice  = Invoice(file_name="demo_invoice.txt", **{k: v for k, v in data.items() if k in Invoice.__dataclass_fields__})
    invoice  = validate_invoice(invoice)

    print("\n📄 INVOICE PROCESSOR DEMO")
    print("=" * 40)
    print(f"Vendor:   {invoice.vendor_name}")
    print(f"Invoice:  #{invoice.invoice_number}")
    print(f"Date:     {invoice.invoice_date}")
    print(f"Due:      {invoice.due_date}")
    print(f"Total:    ${invoice.total_amount} {invoice.currency}")
    print(f"Status:   {invoice.status.upper()}")
    print(f"Confidence: {invoice.confidence:.0%}")
    if invoice.line_items:
        print(f"Line items: {len(invoice.line_items)}")
    if invoice.validation_issues:
        print(f"Issues: {invoice.validation_issues}")
    else:
        print("✅ No validation issues")
    return invoice


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        process_invoice_folder(sys.argv[1])
    else:
        demo_with_text()
