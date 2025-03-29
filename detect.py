import re
import logging
import spacy
import cv2
import numpy as np
import os
from pdf2image import convert_from_path
from paddleocr import PaddleOCR  # Import PaddleOCR
from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine
from mtcnn import MTCNN  # Import MTCNN for face detection

# Initialize Presidio Analyzer and Anonymizer
analyzer = AnalyzerEngine()
anonymizer = AnonymizerEngine()

# Load spaCy NLP model for entity recognition
nlp = spacy.load("en_core_web_sm")

# Initialize PaddleOCR
ocr = PaddleOCR(use_angle_cls=True, lang="en")  # Set language to English

# Define regex patterns for PII detection
PII_REGEX_PATTERNS = {
    "Aadhaar Number": r"\b\d{4} \d{4} \d{4}\b|\b\d{12}\b(?!\d)",  # Added format with spaces (1234 1234 1234)
    "Aadhaar VID": r"\b(?:VID\s*:\s*)?9\d{3}(?:\s*\d{4}){3}\b",
    "PAN Number": r"\b[A-Z]{5}[0-9]{4}[A-Z]\b",
    "Driving License": r"\b[A-Z]{2}[0-9]{2}\s?[0-9]{11}\b|\b[A-Z]{2}\d{12,14}\b",  # Updated for Driving License Number
    "Voter ID": r"\b[A-Z]{2,4}[-\s]?[0-9]{7,10}\b",
    "Passport Number": r"\b[A-Z][0-9]{7}\b",  # Passport number pattern
    "Phone Number": r"\b\d{10}\b",
    "Pincode": r"\b[5][0-9]{5}\b",  
    "Date of Birth": r"(?i)\b(?:DOB|DateOfBirth|Date of Birth|D\.O\.B\.|Birth Date|Age)[:\s]*(\d{1,2}[-/\s.]\d{1,2}[-/\s.]\d{4})\b|\b(?:DOB|DateOfBirth)(\d{1,2}[-/\s.]\d{1,2}[-/\s.]\d{4})\b",
    "Reference Number": r"\b[A-Z]{5}\d{8}\b",  # Added pattern for Reference Number
    "Moter ID": r"\bDL\d{7}/\d{2}\b",  # Added pattern for Moter ID
    "Gender": r"\b(?:Male|Female|M|F)\b"  # Added pattern for Gender
}

ADDRESS_KEYWORDS = ["Address", "Permanent Address", "Residential Address", "Present Address", "Correspondence Address", "Location", "City", "Pincode"]
AADHAAR_KEYWORDS = ["Unique Identification Authority", "Your Aadhaar No", "Enrolment No", "Issue Date", "Download Date", "Signaturevalid"]
IGNORED_LOCATIONS = {"Government", "India", "Signaturevalid"}
PINCODE_PATTERN = r"\b[1-9][0-9]{5}\b"

# Words to exclude from all categories
EXCLUDED_WORDS = {
    "Andhra Pradesh", "Unique Identification", "Download Date", 
    "helpuidal.gov.in", "signature verify", "Signat Veritied", "Your Aadhaar", "Enrolment No", "Address"
}
# Regex pattern for detecting names
NAME_PATTERN = r"\b[A-Z][a-z]+ [A-Z][a-z]+\b"

# Keywords for passport-related PII
PASSPORT_KEYWORDS = ["Given Name(s)", "Surname", "Passport Number", "Date of Birth", "Place of Birth", "Gender"]

def convert_pdf_to_images(pdf_path, output_folder="pdf_images"):
    """Convert PDF pages to images and return image file paths."""
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    images = convert_from_path(pdf_path)
    image_paths = []

    for i, image in enumerate(images):
        image_path = os.path.join(output_folder, f"page_{i}.png")
        image.save(image_path, "PNG")
        image_paths.append(image_path)

    return image_paths  # Return list of image file paths

def extract_qr_data(image_path):
    """Extracts data from QR code using OpenCV"""
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Unable to load image from {image_path}")
        return None

    detector = cv2.QRCodeDetector()
    data, bbox, _ = detector.detectAndDecode(image)

    return data if bbox is not None and data else None

def detect_faces(image_path):
    """Detects faces in the given image using MTCNN and returns bounding boxes."""
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Unable to load image from {image_path}")
        return []

    # Resize the image to make faces larger
    scale_factor = 2  # Increase this value to make the image larger
    resized_image = cv2.resize(image, (int(image.shape[1] * scale_factor), int(image.shape[0] * scale_factor)))

    # Initialize MTCNN detector
    detector = MTCNN()

    # Detect faces in the resized image
    faces = detector.detect_faces(resized_image)

    # Extract bounding boxes
    bounding_boxes = []
    for face in faces:
        x, y, width, height = face['box']
        bounding_boxes.append((x, y, width, height))

      # Return list of bounding boxes (x, y, w, h)
    if not bounding_boxes:
        # Convert resized image to grayscale for Haar Cascade
        gray = cv2.cvtColor(resized_image, cv2.COLOR_BGR2GRAY)
        # Load Haar Cascade classifier
        haar_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        # Detect faces with Haar Cascade
        faces_haar = haar_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(30, 30)
        )
        # Add Haar detections to bounding boxes
        for (x, y, w, h) in faces_haar:
            bounding_boxes.append((x, y, w, h))
    return bounding_boxes



def extract_text_from_image(image_path):
    """Extracts text from an image using PaddleOCR."""
    result = ocr.ocr(image_path, cls=True)
    extracted_text = ""
    for line in result:
        for word in line:
            extracted_text += word[1][0] + " "  # Extract the text from PaddleOCR result
    return extracted_text.strip()

def extract_text_from_pdf(pdf_path):
    """Extracts text from a PDF using PaddleOCR."""
    image_paths = convert_pdf_to_images(pdf_path)
    extracted_text = ""
    for image_path in image_paths:
        extracted_text += extract_text_from_image(image_path) + "\n"
    return extracted_text.strip()

def extract_address_from_aadhaar(text):
    """Extracts address from Aadhaar card text."""
    lines = text.split("\n")
    address_lines = []
    pincode_found = None

    for i, line in enumerate(lines):
        line = line.strip()

        if any(keyword in line for keyword in AADHAAR_KEYWORDS):
            continue

        if re.search(PINCODE_PATTERN, line):
            pincode_found = line
            address_lines = lines[max(0, i - 3): i + 1]
            break

    full_address = " ".join(address_lines)
    doc = nlp(full_address)
    location_entities = [ent.text for ent in doc.ents if ent.label_ in ["GPE", "LOC"]]

    return full_address if location_entities else None



def detect_gender(text):
    """Detects gender from the text."""
    gender_keywords = ["FEMALE", "MALE", "Female", "Male", "M", "F"]
    detected_gender = None

    # Search for gender keywords with word boundaries
    for keyword in gender_keywords:
        if re.search(rf"\b{re.escape(keyword)}\b", text, re.IGNORECASE):
            detected_gender = keyword.upper() if keyword.upper() in ["MALE", "FEMALE"] else keyword
            break

    return detected_gender

def detect_passport_pii(text):
    """Detects passport-related PII from the text."""
    passport_pii = {}

    # Extract name after "Given Name(s)"
    given_name_match = re.search(r"(?i)Given Name\(s\)[:\s]*([A-Za-z ]+)", text)
    if given_name_match:
        passport_pii["Name"] = given_name_match.group(1).strip()

    # Extract place of birth
    place_of_birth_match = re.search(r"(?i)Place of Birth[:\s]*([A-Za-z ]+)", text)
    if place_of_birth_match:
        passport_pii["Place of Birth"] = place_of_birth_match.group(1).strip()

    return passport_pii

def detect_pii(text):
    """Detects PII in the given text using regex and NLP."""
    detected_pii = {}

    # Modified Aadhaar number detection to ensure only one
    aadhaar_matches = re.findall(PII_REGEX_PATTERNS["Aadhaar Number"], text)
    if aadhaar_matches:
        detected_pii["Aadhaar Number"] = [aadhaar_matches[0]]  # Take only the first match
    
    

    for category, pattern in PII_REGEX_PATTERNS.items():
        if category == "Aadhaar Number":
            continue  # Skip Aadhaar Number as it's already handled above

        matches = re.findall(pattern, text)
        if matches:
            if category == "Date of Birth":
                # Extract DOB values and clean them
                matches = [match[0] if isinstance(match, tuple) else match for match in matches]  # Handle tuple matches
                matches = [match.replace("Date of Birth ", "").replace("DOB ", "").replace("Age:", "").strip() for match in matches]
            detected_pii[category] = list(set(matches))  

    doc = nlp(text)
    persons = set()
    locations = set()

    # Detect names using spaCy NER
    for ent in doc.ents:
        entity_text = ent.text.strip()

        if ent.label_ == "PERSON":
            # Remove any numbers from the person name and exclude if it matches excluded words
            cleaned_name = re.sub(r'\d+', '', entity_text).strip()
            if (not any(ex_word in cleaned_name for ex_word in EXCLUDED_WORDS) and 
                re.match(NAME_PATTERN, cleaned_name) and 
                cleaned_name):
                persons.add(" ".join(cleaned_name.split()))

        elif ent.label_ in ["GPE", "LOC"] and entity_text not in IGNORED_LOCATIONS:
            locations.add(entity_text)

    # Detect names based on keywords: "Surname", "Names)", "Name/"
    name_keywords = ["Surname", "Names)", "Name/","Name:"]
    for keyword in name_keywords:
        # Find the first word after the keyword
        match = re.search(rf"(?i){re.escape(keyword)}[\s:]*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)", text)
        if match:
            name = match.group(1).strip()
            if name and not any(ex_word in name for ex_word in EXCLUDED_WORDS):
                persons.add(name)

    # Detect names after "Name" (first 2 words)
    name_match = re.search(r"(?i)Name[\s:]*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)", text)
    if name_match:
        name = name_match.group(1).strip()
        if name and not any(ex_word in name for ex_word in EXCLUDED_WORDS):
            persons.add(name)

    name_match1 = re.search(r"(?i)Name:\s*([A-Z]\s*[A-Z]+)", text)
    if name_match1:
        name = name_match1.group(1).strip()
        if name and not any(ex_word in name for ex_word in EXCLUDED_WORDS):
            persons.add(name)

    # Detect names after "Driving License" (first 3 words)
    driving_license_match = re.search(r"(?i)Driving License[\s:]*([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})", text)
    if driving_license_match:
        name = driving_license_match.group(1).strip()
        if name and not any(ex_word in name for ex_word in EXCLUDED_WORDS):
            persons.add(name)

    is_aadhaar_document = any(keyword in text for keyword in AADHAAR_KEYWORDS)

    if is_aadhaar_document:
        aadhaar_address = extract_address_from_aadhaar(text)
        if aadhaar_address:
            detected_pii["LOCATION"] = aadhaar_address

    contains_address = any(keyword in text for keyword in ADDRESS_KEYWORDS)

    presidio_results = analyzer.analyze(text=text, entities=["PERSON", "LOCATION"], language="en")

    for result in presidio_results:
        entity = result.entity_type
        detected_value = text[result.start:result.end].strip()

        if entity == "PERSON":
            # Remove numbers from person names
            cleaned_value = re.sub(r'\d+', '', detected_value).strip()
            if (not any(ex_word in cleaned_value for ex_word in EXCLUDED_WORDS) and 
                re.match(NAME_PATTERN, cleaned_value) and 
                cleaned_value):
                persons.add(" ".join(cleaned_value.split()))
        elif entity == "LOCATION" and detected_value not in IGNORED_LOCATIONS:
            locations.add(detected_value)

    if persons:
        detected_pii["PERSON"] = list(persons)

    if not is_aadhaar_document and contains_address and locations:
        detected_pii["LOCATION"] = list(locations)

    # Detect additional addresses from text using NLP

    # If Driving License is detected, remove Voter ID from the detected PII
    if "Driving License" in detected_pii:
        detected_pii.pop("Voter ID", None)
    if "Aadhaar Number" in detected_pii:  # New condition for Aadhaar
        detected_pii.pop("Voter ID", None)
    if "PAN Number" in detected_pii:  # New condition for PAN
        detected_pii.pop("Voter ID", None)
    if "PAN Number" in detected_pii:  # New condition for PAN
        detected_pii.pop("Gender", None)
    # Detect gender
    detected_gender = detect_gender(text)
    if detected_gender:
        detected_pii["Gender"] = detected_gender

    # Detect passport-related PII
    passport_pii = detect_passport_pii(text)
    if passport_pii:
        detected_pii.update(passport_pii)

    return detected_pii

def process_document(file_path):
    extracted_text = ""
    face_detected = False
    qr_data = None

    if file_path.lower().endswith(".pdf"):
        extracted_text = extract_text_from_pdf(file_path)
        image_paths = convert_pdf_to_images(file_path)

        for image_path in image_paths:
            if not qr_data:
                qr_data = extract_qr_data(image_path)
            if not face_detected:
                face_detected = len(detect_faces(image_path)) > 0
           

    else:
        extracted_text = extract_text_from_image(file_path)
        qr_data = extract_qr_data(file_path)
        face_detected = len(detect_faces(file_path)) > 0

    if not extracted_text.strip():
        logging.warning("No text extracted from the document.")
        return {}
    #print("\nExtracted Text:\n", extracted_text)

    pii_data = detect_pii(extracted_text)

    if qr_data:
        pii_data["QR Data"] = qr_data

    pii_data["Face Detected"] = face_detected
    return pii_data

# if __name__ == "__main__":
#     file_path = input("Enter the file path: ")
#     pii_info = process_document(file_path)

#     if pii_info:
#         print("\nDetected PII:")
#         for category, values in pii_info.items():
#             if isinstance(values, bool):  # Handle boolean values separately
#                 print(f"{category}: {values}")
#             else:
#                 cleaned_values = {str(value).strip() for value in values}
#                 print(f"{category}: {', '.join(cleaned_values)}")
#     else:
#         print("No PII detected.")