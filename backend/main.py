import os

from flask import Flask, jsonify
from app.routes.sudoku_routes import sudoku_bp

FRONTEND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "frontend")

def create_app():
    # The page and the API share an origin, so no CORS setup is needed
    app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")

    @app.route("/")
    def index():
        return app.send_static_file("index.html")

    @app.route("/api/health")
    def health():
        return jsonify({
            "name": "Sudoku Solver API",
            "version": "1.0",
            "status": "active"
        })

    # Register blueprints with prefix for better versioning/grouping
    app.register_blueprint(sudoku_bp, url_prefix="/api/sudoku")

    return app

if __name__ == "__main__":
    app = create_app()
    # In production, use a proper WSGI server like gunicorn
    # The debugger can run code, so it stays off unless FLASK_DEBUG=1
    debug = os.environ.get("FLASK_DEBUG", "0").lower() in ("1", "true")
    app.run(host="0.0.0.0", port=5000, debug=debug)
