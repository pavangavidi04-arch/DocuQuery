
import pymupdf

def extract_text_from_pdf(pdf_path):

    # Open the PDF document
    document = pymupdf.open(pdf_path)

    extracted_pages = []

    # Read each page individually
    for page_number, page in enumerate(document, start=1):

        # Extract text from the current page
        text = page.get_text()

        # Store page number and extracted text
        if text.strip():
            extracted_pages.append({
                "page_number": page_number,
                "text": text
            })

    # Close the PDF
    document.close()

    return extracted_pages