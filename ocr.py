import logging
from pdf2image import convert_from_path
from paddleocr import PaddleOCR

# Initialize PaddleOCR
ocr = PaddleOCR(use_angle_cls=True, lang="en")

def extract_text_from_image(image_path):
    try:
        result = ocr.ocr(image_path, cls=True)
        extracted_text = " ".join([line[1][0] for res in result for line in res])
        return extracted_text.strip()
    except Exception as e:
        logging.error(f"Error during text extraction from image: {e}")
        return ""

def extract_text_from_pdf(pdf_path):
    try:
        text = ""
        images = convert_from_path(pdf_path)
        for i, image in enumerate(images):
            image_path = f"temp_page_{i+1}.jpg"
            image.save(image_path, "JPEG")
            text += extract_text_from_image(image_path) + "\n"
        return text.strip()
    except Exception as e:
        logging.error(f"Error during text extraction from PDF: {e}")
        return ""

# if __name__ == "__main__":
#       file_path = input("Enter the file path (image/PDF): ").strip()
#       if file_path.lower().endswith(".pdf"):
#           result = extract_text_from_pdf(file_path)
#       else:
#           result = extract_text_from_image(file_path)
#           print(result)
