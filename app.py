from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import logging
from werkzeug.utils import secure_filename
import tempfile
import shutil
from datetime import datetime

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Import functions from redact.py
from redact import (
    process_document_wrapper,
    redact_image,
    redact_pdf,
    lock_pdf,
    unlock_pdf,
    UPLOAD_FOLDER
)

# Configuration
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 25 * 1024 * 1024  # 16MB limit
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('app.log'),
        logging.StreamHandler()
    ]
)

ALLOWED_EXTENSIONS = {'pdf', 'png', 'jpg', 'jpeg'}

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/health', methods=['GET'])
def health_check():
    """Endpoint to check if the server is running"""
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "endpoints": {
            "/process": "POST - Process documents",
            "/download/<filename>": "GET - Download processed files"
        }
    }), 200

@app.route('/process', methods=['POST'])
def process_file():
    """Main endpoint for document processing"""
    start_time = datetime.now()
    app.logger.info(f"Starting file processing at {start_time}")
    
    # Check if file was uploaded
    if 'file' not in request.files:
        app.logger.error("No file part in request")
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files['file']
    if file.filename == '':
        app.logger.error("No selected file")
        return jsonify({"error": "No selected file"}), 400
        
    if not allowed_file(file.filename):
        app.logger.error(f"Invalid file type: {file.filename}")
        return jsonify({"error": "File type not allowed. Allowed types: PDF, PNG, JPG, JPEG"}), 400
    
    try:
        # Save the uploaded file
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        app.logger.info(f"File saved temporarily at {file_path}")

        # Get action from form data
        action = request.form.get('action', 'detect')  # Default to detect if not specified
        
        # Handle PII detection
        if action == 'detect':
            app.logger.info("Starting PII detection")
            pii_data = process_document_wrapper(file_path)
            app.logger.info(f"PII detection completed")
            
            if not pii_data:
                return jsonify({"message": "No PII detected"}), 200
            return jsonify({"pii_data": pii_data}), 200
        
        # Handle redaction
        elif action == 'redact':
            pii_values = request.form.get('pii_values', '').split(',')
            clean_pii_values = [v.strip() for v in pii_values if v.strip()]
            redact_faces = request.form.get('redact_faces', 'true').lower() == 'true'
            print(clean_pii_values)
            if filename.lower().endswith('.pdf'):
                output_path = redact_pdf(file_path, clean_pii_values, redact_faces)
            else:
                output_path = redact_image(file_path, clean_pii_values, redact_faces)    
            if not output_path:
                raise ValueError("Redaction failed - no output file created")
            
            return jsonify({
                "message": "Redaction successful",
                "output": os.path.basename(output_path)
            }), 200
        
        # Handle encryption
        elif action == 'encrypt':
            password = request.form.get('password')
            if not password:
                raise ValueError("Password is required for encryption")
                
            output_filename = f"encrypted_{filename}"
            output_path = os.path.join(app.config['UPLOAD_FOLDER'], output_filename)
            
            if not lock_pdf(file_path, output_path, password):
                raise ValueError("Encryption failed")
            
            return jsonify({
                "message": "Encryption successful",
                "output": output_filename
            }), 200
        
        # Handle decryption
        elif action == 'decrypt':
            password = request.form.get('password')
            if not password:
                raise ValueError("Password is required for decryption")
                
            output_filename = f"decrypted_{filename}"
            output_path = os.path.join(app.config['UPLOAD_FOLDER'], output_filename)
            
            if not unlock_pdf(file_path, output_path, password):
                raise ValueError("Decryption failed - incorrect password or invalid file")
            
            return jsonify({
                "message": "Decryption successful",
                "output": output_filename
            }), 200
        
        else:
            raise ValueError(f"Invalid action: {action}")

    except Exception as e:
        error_time = datetime.now()
        processing_time = (error_time - start_time).total_seconds()
        app.logger.error(f"Error at {error_time}: {str(e)}")
        app.logger.error(f"Failed after {processing_time:.2f} seconds")
        return jsonify({
            "error": str(e),
            "processing_time": processing_time
        }), 500
        
    finally:
        # Clean up original file
        if 'file_path' in locals() and os.path.exists(file_path):
            os.remove(file_path)
            app.logger.info(f"Cleaned up temporary file: {file_path}")

@app.route('/download/<filename>', methods=['GET'])
def download_file(filename):
    """Endpoint for downloading processed files"""
    try:
        return send_from_directory(
            app.config['UPLOAD_FOLDER'],
            filename,
            as_attachment=True
        )
    except Exception as e:
        app.logger.error(f"Download failed: {str(e)}")
        return jsonify({"error": "File not found"}), 404

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000, debug=True)