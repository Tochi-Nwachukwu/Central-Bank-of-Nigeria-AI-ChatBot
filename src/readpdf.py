# The intention of this function is to read the pdf files that come in. it would take a url, and read the url
import urllib.request
import urllib.parse
from io import BytesIO
from .logger import Logger
from pypdf import PdfReader

component_name = "PDF READER"

logger = Logger()


class PDFReader:
    def __init__(self, data) -> None:
        self.data = data
        self.pdf_url = self.data["link"]
        self.base_url = "https://www.cbn.gov.ng"
        # URL-encode the path to handle spaces and special characters
        encoded_path = urllib.parse.quote(self.pdf_url, safe="/:")
        self.url = self.base_url + encoded_path

    def fetch_pdf_file(self):
        self.pdf_content = ""
        try:
            # Add browser-like headers to avoid 403 Forbidden
            headers = {
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                "Accept": "application/pdf,*/*",
                "Accept-Language": "en-US,en;q=0.9",
            }
            request = urllib.request.Request(self.url, headers=headers)
            response = urllib.request.urlopen(request)
            pdf_content = response.read()
            pdf_bytes = BytesIO(pdf_content)
            reader = PdfReader(pdf_bytes)
            print(reader)

            for page_num in range(len(reader.pages)):
                page = reader.pages[page_num]
                text = page.extract_text()
                self.pdf_content += f"{text}"

            return self.pdf_content

        except Exception as e:
            logger.err(component_name, f"An error occurred: {e}")

    def build_meta_data(self):
        metadata = {
            "ref_no": self.data["refNo"],
            "title": self.data["title"],
            "document_description": self.data["description"],
            "document_date": self.data["documentDate"],
            "keywords": self.data["keywords"],
            "link": self.url,
            "id": self.data["id"],
        }
        return metadata

    def build_document(self):
        self.pdf = self.fetch_pdf_file()
        self.pdf_metadata = self.build_meta_data()
        self.doc = {"text": self.pdf, "metadata": self.pdf_metadata}
        logger.log(
            component_name,
            f"Successfully built document. doc id : {self.pdf_metadata["id"]} text-content: {len(self.pdf)} characters",
        )
        return self.doc
