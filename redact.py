import cv2
import logging
import os
import difflib
from pdf2image import convert_from_path
from PIL import Image
from paddleocr import PaddleOCR
from mtcnn import MTCNN
from detect import process_document
import PyPDF2
import tempfile
import shutil
from flask import jsonify

# Configuration
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Initialize PaddleOCR
ocr = PaddleOCR(use_angle_cls=True, lang="en")
# Initialize MTCNN for face detection
face_detector = MTCNN()
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def lock_pdf(input_path, output_path, password):
    """Encrypt a PDF file or image with password protection"""
    try:
        temp_pdf_path = None
        # Convert image to PDF if input is an image
        if input_path.lower().endswith(('.png', '.jpg', '.jpeg')):
            image = Image.open(input_path)
            temp_pdf_path = os.path.join(tempfile.gettempdir(), "temp_image_pdf.pdf")
            image.save(temp_pdf_path, "PDF", resolution=100.0)
            input_path = temp_pdf_path

        with open(input_path, 'rb') as input_file:
            pdf_reader = PyPDF2.PdfReader(input_file)
            pdf_writer = PyPDF2.PdfWriter()

            for page_num in range(len(pdf_reader.pages)):
                pdf_writer.add_page(pdf_reader.pages[page_num])

            pdf_writer.encrypt(password)

            with open(output_path, 'wb') as output_file:
                pdf_writer.write(output_file)

        return True
    except Exception as e:
        logging.error(f"Encryption failed: {e}")
        return False
    finally:
        if temp_pdf_path and os.path.exists(temp_pdf_path):
            os.remove(temp_pdf_path)

def unlock_pdf(input_path, output_path, password):
    """Decrypt a password-protected file and convert to image if applicable"""
    try:
        temp_pdf_path = None
        with open(input_path, 'rb') as input_file:
            pdf_reader = PyPDF2.PdfReader(input_file)
            
            if pdf_reader.is_encrypted:
                if not pdf_reader.decrypt(password):
                    logging.error("Incorrect password or failed to decrypt")
                    return False

            pdf_writer = PyPDF2.PdfWriter()
            for page_num in range(len(pdf_reader.pages)):
                pdf_writer.add_page(pdf_reader.pages[page_num])

            temp_pdf_path = os.path.join(tempfile.gettempdir(), "temp_decrypted.pdf")
            with open(temp_pdf_path, 'wb') as temp_file:
                pdf_writer.write(temp_file)

        # Convert to image if output path has image extension
        if output_path.lower().endswith(('.png', '.jpg', '.jpeg')):
            images = convert_from_path(temp_pdf_path)
            if images:
                images[0].save(output_path)
                logging.info(f"Converted decrypted PDF to image: {output_path}")
            else:
                logging.error("No pages found in decrypted PDF")
                return False
        else:
            shutil.move(temp_pdf_path, output_path)

        return True
    except Exception as e:
        logging.error(f"Decryption failed: {e}")
        return False
    finally:
        if temp_pdf_path and os.path.exists(temp_pdf_path):
            os.remove(temp_pdf_path)

def is_similar(text, pii_list, threshold=0.7):
    """Check if extracted text is similar to any given PII value using fuzzy matching."""
    text = text.strip().lower()
    for pii in pii_list:
        pii = pii.strip().lower()
        similarity = difflib.SequenceMatcher(None, text, pii).ratio()
        if similarity >= threshold:
            return True
    return False

def detect_text_boxes(image_path, pii_values):
    """Detects text bounding boxes containing PII using PaddleOCR."""
    try:
        image = cv2.imread(image_path)
        results = ocr.ocr(image_path, cls=True)
        boxes = []
        
        if not results:
            logging.warning("No OCR results detected.")
            return []

        for result in results:
            if result is None:
                continue
            for word_info in result:
                coordinates, (text, confidence) = word_info
                text = text.strip()

                logging.info(f"Detected Text: '{text}' at {coordinates}")

                # Use fuzzy matching to detect PII values
                if is_similar(text, pii_values):
                    x1, y1 = int(coordinates[0][0]), int(coordinates[0][1])
                    x2, y2 = int(coordinates[2][0]), int(coordinates[2][1])
                    boxes.append((x1, y1, x2, y2))

        return boxes
    except Exception as e:
        logging.error(f"Error in text detection: {e}")
        return []

def detect_faces(image_path):
    """Enhanced face detection combining MTCNN and Haar Cascade with preprocessing."""
    try:
        image = cv2.imread(image_path)
        if image is None:
            logging.error(f"Error: Unable to load image from {image_path}")
            return []
        
        # Initialize face boxes list
        face_boxes = []
        
        # Try MTCNN first with increased confidence threshold
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        faces_mtcnn = face_detector.detect_faces(image_rgb)
        face_boxes = [
            (int(f['box'][0]), int(f['box'][1]), 
             int(f['box'][0] + f['box'][2]), int(f['box'][1] + f['box'][3]))
            for f in faces_mtcnn if f['confidence'] > 0.9
        ]
        
        # If no faces found, use enhanced Haar Cascade
        if not face_boxes:
            logging.info("Trying enhanced Haar Cascade detection...")
            
            # Preprocessing for ID documents
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)
            
            haar_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            faces_haar = haar_cascade.detectMultiScale(
                gray,
                scaleFactor=1.05,
                minNeighbors=4,
                minSize=(40, 40),
                flags=cv2.CASCADE_SCALE_IMAGE
            )
            face_boxes = [(x, y, x+w, y+h) for (x, y, w, h) in faces_haar]
        
        return face_boxes
    except Exception as e:
        logging.error(f"Error in face detection: {e}")
        return []

def redact_image(image_path, pii_values, redact_faces=True):
    """Redact selected PII values and optionally faces from an image."""
    try:
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError("Could not read image file")
            
        text_boxes = detect_text_boxes(image_path, pii_values)
        redacted_path = os.path.join(UPLOAD_FOLDER, f"redacted_{os.path.basename(image_path)}")

        # Redact detected text PII
        for (x1, y1, x2, y2) in text_boxes:
            roi = image[y1:y2, x1:x2]
            blurred = cv2.GaussianBlur(roi, (51, 51), 30)
            image[y1:y2, x1:x2] = blurred

        # Redact faces if enabled
        if redact_faces:
            face_boxes = detect_faces(image_path)
            for (x1, y1, x2, y2) in face_boxes:
                roi = image[y1:y2, x1:x2]
                if roi.size > 0:
                    ksize = 51 if (x2-x1) < 100 or (y2-y1) < 100 else 101
                    blurred = cv2.GaussianBlur(roi, (ksize, ksize), 0)
                    image[y1:y2, x1:x2] = blurred

        cv2.imwrite(redacted_path, image)
        return redacted_path
    except Exception as e:
        logging.error(f"Error during image redaction: {e}")
        return None

def redact_pdf(pdf_path, pii_values, redact_faces=True):
    """Redact selected PII from a PDF."""
    try:
        temp_dir = tempfile.mkdtemp()
        images = convert_from_path(pdf_path, output_folder=temp_dir)
        redacted_images = []

        for i, image in enumerate(images):
            image_path = os.path.join(temp_dir, f"temp_page_{i+1}.jpg")
            image.save(image_path, "JPEG")
            redacted_image_path = redact_image(image_path, pii_values, redact_faces)
            if redacted_image_path:
                redacted_images.append(Image.open(redacted_image_path))

        redacted_pdf_path = os.path.join(UPLOAD_FOLDER, f"redacted_{os.path.basename(pdf_path)}")
        if redacted_images:
            redacted_images[0].save(redacted_pdf_path, save_all=True, append_images=redacted_images[1:])
            return redacted_pdf_path
        return None
    except Exception as e:
        logging.error(f"Error during PDF redaction: {e}")
        return None
    finally:
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)

def process_document_wrapper(file_path):
    """Wrapper for process_document to standardize output format"""
    pii_data = process_document(file_path)
    if not pii_data:
        return None
    
    # Convert all values to lists for consistency
    standardized_data = {}
    for category, values in pii_data.items():
        if isinstance(values, bool):
            standardized_data[category] = [str(values)]
        elif isinstance(values, (list, set)):
            standardized_data[category] = [str(v) for v in values]
        else:
            standardized_data[category] = [str(values)]
    
    return standardized_data