import os
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), '.env'))

from flask import Flask, jsonify
from flask_cors import CORS
from database import init_db
from routes import router

app = Flask(__name__)

# Enable CORS for all routes under /api
CORS(app, resources={r"/api/*": {"origins": "*"}})

# Initialize database
init_db()

# Register the Blueprint router
app.register_blueprint(router)

# Root info route
@app.route('/', methods=['GET'])
def index():
    return jsonify({
        'message': 'Pollin-AI API is running!',
        'endpoints': {
            'upload':  'POST /api/upload',
            'history': 'GET  /api/history',
            'health':  'GET  /api/health'
        },
        'frontend_url': 'http://localhost:5173'
    })

if __name__ == '__main__':
    print("Starting Flask Backend...")
    app.run(host='0.0.0.0', port=5000, threaded=True)
