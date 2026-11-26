
from pdf_processor import extract_text_from_pdf

# PDF location
pdf_path = "sample_documents/company_report.pdf"

# Extract text
pages = extract_text_from_pdf(pdf_path)

# Display results
print("Total pages with extracted text:", len(pages))

for page in pages:

    print("\nPage:", page["page_number"])

    print(page["text"][:500])