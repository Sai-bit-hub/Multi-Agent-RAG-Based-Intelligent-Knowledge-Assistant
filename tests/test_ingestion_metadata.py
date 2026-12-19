import io
import unittest

import fitz
from docx import Document

from app.ingestion import prepare_document


class IngestionLocationTests(unittest.TestCase):
    def test_pdf_chunk_carries_page_number(self):
        pdf = fitz.open()
        page = pdf.new_page()
        page.insert_text((72, 72), "Attendance rules require students to meet the minimum threshold.")
        content = pdf.tobytes()
        pdf.close()

        _, records = prepare_document("policy.pdf", content, "education")
        self.assertEqual(records[0]["metadata"]["page_number"], 1)
        self.assertEqual(records[0]["metadata"]["filename"], "policy.pdf")

    def test_docx_chunk_carries_heading_section(self):
        document = Document()
        document.add_heading("Academic extensions", level=1)
        document.add_paragraph("Submit a written request to the instructor before the assignment deadline.")
        buffer = io.BytesIO()
        document.save(buffer)

        _, records = prepare_document("policy.docx", buffer.getvalue(), "education")
        self.assertEqual(records[0]["metadata"]["section"], "Academic extensions")


if __name__ == "__main__":
    unittest.main()
