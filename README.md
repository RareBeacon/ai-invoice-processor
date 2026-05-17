# 🧾 AI Invoice Processor

> Reads invoices from PDFs and images using GPT-4o Vision, extracts all structured data, validates the math, detects duplicates, flags overdue bills, and exports to CSV for accounting.

## What It Does
Drop a folder of invoices. The agent reads every one — scanned images, PDFs, even photos — extracts all fields, checks the math, detects if the same invoice was submitted twice, and gives you a clean spreadsheet.

**Pipeline:** `Invoice Files → GPT-4o Vision Extraction → Math Validation → Duplicate Detection → Overdue Check → CSV Export`

## Real-World Impact
- Process 50 invoices in under 3 minutes
- Catches duplicate invoice submissions automatically
- Flags overdue bills before they become problems
- Replaces manual data entry entirely

## Tech Stack
| Tool | Role |
|------|------|
| OpenAI GPT-4o Vision | Invoice reading (PDF + image) |
| PyPDF2 | PDF text extraction |
| Python csv | Export |
| MD5 hashing | Duplicate detection |

## Setup
```bash
pip install openai PyPDF2
export OPENAI_API_KEY=your_key

# Process a folder of invoices
python agent.py ./invoices/

# Demo with built-in sample
python agent.py
```

## Extracted Fields
vendor name, email, address, invoice number, date, due date, line items, subtotal, tax, total, currency, payment terms, bank details

## Validation Checks
- ✅ Math: subtotal + tax = total
- ✅ Line items sum = subtotal
- ✅ Duplicate detection (same vendor + invoice# + amount)
- ✅ Overdue date flagging

---
**Built by Philip** | AI Agents & Automation Specialist
