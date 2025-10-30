"""
TaniCare - Palm Tree Detection Web Application
Main Flask Application
"""
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import os
from pathlib import Path
from palm_detector import PalmTreeDetector
import base64
from io import BytesIO

app = Flask(__name__)

# Configuration
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['RESULT_FOLDER'] = 'results'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'bmp', 'tiff'}

# Create necessary directories
Path(app.config['UPLOAD_FOLDER']).mkdir(parents=True, exist_ok=True)
Path(app.config['RESULT_FOLDER']).mkdir(parents=True, exist_ok=True)

# Initialize detector (model path akan disesuaikan)
MODEL_PATH = 'models/ai_odpalmoiltree.pt'  # Sesuaikan dengan lokasi model Anda
detector = None

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def init_detector():
    """Initialize detector lazily"""
    global detector
    if detector is None:
        if os.path.exists(MODEL_PATH):
            detector = PalmTreeDetector(MODEL_PATH)
        else:
            print(f"⚠️ Warning: Model not found at {MODEL_PATH}")
            print("   Please place your best.pt model file in the 'models' folder")
    return detector

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload and detection"""
    try:
        # Check if file is present
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Allowed: png, jpg, jpeg, bmp, tiff'}), 400
        
        # Get parameters
        conf_threshold = float(request.form.get('confidence', 0.25))
        iou_threshold = float(request.form.get('iou', 0.45))
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Initialize detector
        det = init_detector()
        if det is None:
            return jsonify({'error': 'Model not loaded. Please add best.pt to models folder'}), 500
        
        # Perform detection
        result = det.detect(
            image_path=filepath,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold
        )
        
        # Draw circles and get result image
        result_image = det.draw_circles(result['detections'])
        
        # Convert result image to base64
        buffered = BytesIO()
        result_image.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        
        # Prepare response
        response_data = {
            'success': True,
            'total_trees': result['total_trees'],
            'detections': result['detections'],
            'image': f'data:image/png;base64,{img_str}',
            'parameters': {
                'confidence': conf_threshold,
                'iou': iou_threshold
            }
        }
        
        return jsonify(response_data)
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """Serve uploaded files"""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/health')
def health():
    """Health check endpoint"""
    model_status = 'loaded' if detector is not None else 'not_loaded'
    model_exists = os.path.exists(MODEL_PATH)
    return jsonify({
        'status': 'healthy',
        'model_path': MODEL_PATH,
        'model_exists': model_exists,
        'model_status': model_status
    })

if __name__ == '__main__':
    print("="*80)
    print("🌴 TaniCare - Palm Tree Detection System")
    print("="*80)
    print(f"📁 Upload folder: {app.config['UPLOAD_FOLDER']}")
    print(f"📁 Model path: {MODEL_PATH}")
    print(f"🌐 Starting server at http://localhost:5000")
    print("="*80)
    
    # Create models directory if not exists
    Path('models').mkdir(exist_ok=True)
    
    app.run(debug=True, host='0.0.0.0', port=5000)
