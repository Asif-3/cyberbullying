"""
Cyberbullying Detection System - Main Flask Application
Promoting Security and Trust on Social Networks
"""
import os
import json
import time
from datetime import datetime
from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO, emit

import config
from modules.database import DatabaseManager
from modules.preprocessing import TextPreprocessor
from modules.detection import CyberbullyingDetector
from modules.explainability import ExplainabilityEngine
from modules.stream_ingestion import StreamSimulator
from modules.feedback import FeedbackManager

# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = config.SECRET_KEY
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# Initialize modules
print("[System] Initializing Cyberbullying Detection System...")
db = DatabaseManager()
db.seed_database() # Pre-populate database for demonstration
preprocessor = TextPreprocessor()
detector = CyberbullyingDetector()
xai_engine = ExplainabilityEngine(detector)
stream = StreamSimulator(bully_ratio=0.35)
feedback_mgr = FeedbackManager(db)

print("[System] All modules initialized successfully!")

# ─── Page Routes ────────────────────────────────────────────

@app.route('/')
def dashboard():
    return render_template('dashboard.html')

@app.route('/analytics')
def analytics():
    return render_template('analytics.html')

@app.route('/history')
def history():
    return render_template('history.html')

@app.route('/settings')
def settings():
    return render_template('settings.html')

# ─── API Routes ─────────────────────────────────────────────

@app.route('/api/analyze', methods=['POST'])
def analyze_text():
    """Analyze a single text for cyberbullying."""
    data = request.get_json()
    text = data.get('text', '')
    xai_method = data.get('xai_method', 'lime')

    if not text.strip():
        return jsonify({'error': 'Empty text provided'}), 400

    # Detect
    result = detector.predict(text)

    # Explain
    explanation = xai_engine.explain(text, method=xai_method)
    attention = xai_engine.get_attention_weights(text)

    # Store in database
    post = db.add_flagged_post(
        text=text,
        source=data.get('source', 'manual'),
        author=data.get('author', 'user'),
        prediction=result['prediction'],
        prediction_label=result['label'],
        confidence=result['confidence'],
        severity=result['severity'],
        subcategory=result['subcategory'],
        explanation_shap=explanation if xai_method == 'shap' else {},
        explanation_lime=explanation if xai_method == 'lime' else {},
        attention_data=attention
    )

    return jsonify({
        'result': result,
        'explanation': explanation,
        'attention': attention,
        'post_id': post['id']
    })

@app.route('/api/posts', methods=['GET'])
def get_posts():
    """Get flagged posts with filtering."""
    limit = request.args.get('limit', 50, type=int)
    offset = request.args.get('offset', 0, type=int)
    status = request.args.get('status', 'all')
    severity = request.args.get('severity', 'all')
    return jsonify(db.get_flagged_posts(limit, offset, status, severity))

@app.route('/api/posts/<int:post_id>', methods=['GET'])
def get_post(post_id):
    """Get a single post."""
    post = db.get_post_by_id(post_id)
    if post:
        return jsonify(post)
    return jsonify({'error': 'Post not found'}), 404

@app.route('/api/moderate', methods=['POST'])
def moderate_post():
    """Submit moderator action."""
    data = request.get_json()
    post_id = data.get('post_id')
    action = data.get('action')  # confirmed, rejected
    notes = data.get('notes', '')
    result = feedback_mgr.submit_feedback(post_id, action, notes)
    return jsonify(result)

@app.route('/api/posts/delete', methods=['POST'])
def delete_posts():
    """Bulk delete posts by IDs."""
    data = request.get_json() or {}
    post_ids = data.get('post_ids', [])
    if not post_ids:
        return jsonify({'error': 'No post IDs provided'}), 400
    try:
        db.delete_posts(post_ids)
        return jsonify({'success': True, 'deleted_count': len(post_ids)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/statistics', methods=['GET'])
def get_statistics():
    """Get system statistics."""
    stats = db.get_statistics()
    model_info = detector.get_model_info()
    stream_status = stream.get_status()
    feedback_stats = feedback_mgr.get_feedback_stats()
    return jsonify({
        'detection': stats,
        'model': model_info,
        'stream': stream_status,
        'feedback': feedback_stats
    })

@app.route('/api/stream/start', methods=['POST'])
def start_stream():
    """Start the stream simulator."""
    interval = request.get_json().get('interval', 2) if request.is_json else 2
    stream.start(interval=interval)
    return jsonify({'status': 'started', 'info': stream.get_status()})

@app.route('/api/stream/stop', methods=['POST'])
def stop_stream():
    """Stop the stream simulator."""
    stream.stop()
    return jsonify({'status': 'stopped', 'info': stream.get_status()})

@app.route('/api/stream/status', methods=['GET'])
def stream_status():
    """Get stream status."""
    return jsonify(stream.get_status())

@app.route('/api/model/info', methods=['GET'])
def model_info():
    """Get model information."""
    return jsonify(detector.get_model_info())

# ─── Settings API Routes ───────────────────────────────────

@app.route('/api/settings', methods=['GET'])
def get_settings():
    """Retrieve dynamic system settings."""
    return jsonify({
        'confidence_threshold': config.CONFIDENCE_THRESHOLD,
        'stream_interval': config.STREAM_INTERVAL,
        'bully_ratio': stream.bully_ratio,
        'default_xai': 'lime',
        'model_name': config.MODEL_NAME
    })

@app.route('/api/settings', methods=['POST'])
def update_settings():
    """Update and persist dynamic system settings."""
    data = request.get_json() or {}
    
    old_model_name = config.MODEL_NAME
    
    # Persist via config utility
    config.save_settings(data)
    
    # Update running instances
    if 'bully_ratio' in data:
        stream.bully_ratio = float(data['bully_ratio'])
        
    # Reload model if architecture changed
    if config.MODEL_NAME != old_model_name:
        print(f"[System] Model architecture changed from {old_model_name} to {config.MODEL_NAME}. Re-loading model...")
        detector._load_model()
        
    return jsonify({'success': True, 'settings': {
        'confidence_threshold': config.CONFIDENCE_THRESHOLD,
        'stream_interval': config.STREAM_INTERVAL,
        'bully_ratio': stream.bully_ratio,
        'model_name': config.MODEL_NAME
    }})

# ─── Active Learning Retraining API ────────────────────────

# Thread-safe retraining state tracking
retraining_status = {
    'in_progress': False,
    'status': 'idle', # idle, training, reloading, completed, failed
    'progress': 0,
    'error': None,
    'last_trained_at': None
}

def run_retraining_thread(feedback_data, feedback_ids):
    global retraining_status
    try:
        retraining_status['in_progress'] = True
        retraining_status['status'] = 'training'
        retraining_status['progress'] = 20
        retraining_status['error'] = None
        
        # 1. Append feedback and train model
        import train_model
        retraining_status['progress'] = 45
        train_model.retrain_model_with_feedback(feedback_data, epochs=2, batch_size=4)
        
        # 2. Reload updated model in running memory
        retraining_status['progress'] = 75
        retraining_status['status'] = 'reloading'
        detector._load_model()
        
        # 3. Mark feedback logs as processed
        db.mark_feedback_retrained(feedback_ids)
        
        retraining_status['progress'] = 100
        retraining_status['status'] = 'completed'
        retraining_status['last_trained_at'] = datetime.utcnow().isoformat()
        print("[Retrain] Active learning retraining complete. Model hot-loaded successfully!")
    except Exception as e:
        print(f"[Retrain] Active learning retraining failed: {e}")
        retraining_status['status'] = 'failed'
        retraining_status['error'] = str(e)
    finally:
        retraining_status['in_progress'] = False

@app.route('/api/model/retrain', methods=['POST'])
def trigger_retrain():
    """Trigger active learning model retraining using feedback data in a background thread."""
    global retraining_status
    if retraining_status['in_progress']:
        return jsonify({'error': 'Retraining is already in progress.'}), 400
        
    feedback_data = feedback_mgr.get_retraining_data()
    if not feedback_data:
        return jsonify({'error': 'No new moderator feedback logs available for retraining.'}), 400
        
    feedback_ids = [item['feedback_id'] for item in feedback_data]
    
    # Spawn background thread to prevent Flask blocking
    import threading
    thread = threading.Thread(target=run_retraining_thread, args=(feedback_data, feedback_ids), daemon=True)
    thread.start()
    
    return jsonify({
        'success': True,
        'message': 'Active learning model retraining initiated on background thread.'
    })

@app.route('/api/model/retrain/status', methods=['GET'])
def get_retrain_status():
    """Retrieve status/progress of active learning retraining."""
    global retraining_status
    return jsonify(retraining_status)

# ─── WebSocket Events ───────────────────────────────────────

@socketio.on('connect')
def handle_connect():
    print('[WebSocket] Client connected')
    emit('status', {'message': 'Connected to Cyberbullying Detection System'})

@socketio.on('start_stream')
def handle_start_stream(data=None):
    """Start streaming and processing posts via WebSocket."""
    interval = (data or {}).get('interval', 3)
    stream.start(interval=interval)
    emit('stream_status', {'running': True})

    def process_stream():
        while stream.running:
            post = stream.get_next()
            if post:
                result = detector.predict(post['text'])
                explanation = xai_engine.explain(post['text'], method='lime')
                attention = xai_engine.get_attention_weights(post['text'])
                stored = db.add_flagged_post(
                    text=post['text'], source=post['source'], author=post['author'],
                    prediction=result['prediction'], prediction_label=result['label'],
                    confidence=result['confidence'], severity=result['severity'],
                    subcategory=result['subcategory'],
                    explanation_lime=explanation, attention_data=attention
                )
                socketio.emit('new_detection', {
                    'post': stored, 'result': result,
                    'explanation': explanation, 'attention': attention
                })
            socketio.sleep(1)

    socketio.start_background_task(process_stream)

@socketio.on('stop_stream')
def handle_stop_stream():
    stream.stop()
    emit('stream_status', {'running': False})

@socketio.on('analyze_text')
def handle_analyze(data):
    text = data.get('text', '')
    if text.strip():
        result = detector.predict(text)
        explanation = xai_engine.explain(text, method=data.get('xai_method', 'lime'))
        attention = xai_engine.get_attention_weights(text)
        stored = db.add_flagged_post(
            text=text, source='manual', author='moderator',
            prediction=result['prediction'], prediction_label=result['label'],
            confidence=result['confidence'], severity=result['severity'],
            subcategory=result['subcategory'],
            explanation_lime=explanation, attention_data=attention
        )
        emit('analysis_result', {
            'post': stored, 'result': result,
            'explanation': explanation, 'attention': attention
        })


if __name__ == '__main__':
    # Trigger reload
    print("\n" + "="*60)
    print("  Cyberbullying Detection System")
    print("  Promoting Security and Trust on Social Networks")
    print("="*60)
    print(f"  Model: {config.MODEL_NAME}")
    print(f"  Device: {detector.device}")
    print(f"  Dashboard: http://localhost:5000")
    print("="*60 + "\n")
    socketio.run(app, host='0.0.0.0', port=5000, debug=config.DEBUG, allow_unsafe_werkzeug=True)
