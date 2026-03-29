from flask import Blueprint, request, jsonify
from werkzeug.utils import secure_filename
from database import save_scan, get_history
from model_engine import predict_image

# Create the Blueprint router (prefix all routes with /api)
router = Blueprint('router', __name__, url_prefix='/api')


@router.route('/upload', methods=['POST'])
def upload_file():
    if 'image' not in request.files:
        return jsonify({'error': 'No image part in the request'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    filename = secure_filename(file.filename)
    image_bytes = file.read()

    try:
        predicted_class, confidence, crop_type, is_pollinated = predict_image(image_bytes)
        save_scan(filename, predicted_class, confidence, crop_type, is_pollinated)

        return jsonify({
            'success': True,
            'prediction': predicted_class,
            'confidence': float(f"{confidence:.2f}"),
            'crop_type': crop_type,
            'is_pollinated': is_pollinated
        })
    except Exception as e:
        print(f"Error processing image: {e}")
        return jsonify({'error': str(e)}), 500


@router.route('/history', methods=['GET'])
def history():
    try:
        limit = int(request.args.get('limit', 10))
        scans = get_history(limit)
        return jsonify({'success': True, 'history': scans})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@router.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'ok', 'message': 'Pollin-AI is running!'})
