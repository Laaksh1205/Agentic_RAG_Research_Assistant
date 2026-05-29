import fitz  # PyMuPDF
from pathlib import Path

pdf_path = Path("documents/Openclaw_Research_Report.pdf")
out_path = Path("graphify-out/Openclaw_Research_Report.txt")

if pdf_path.exists():
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    out_path.write_text(text, encoding="utf-8")
    print(f"Extracted {len(text)} characters from PDF")
else:
    print("PDF does not exist")
