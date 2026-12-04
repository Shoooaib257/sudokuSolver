import os

from flask import Flask, jsonify
from app.routes.sudoku_routes import sudoku_bp

PUBLIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "public")

# Vercel rejects request bodies over 4.5 MB; the page shrinks photos well below this
MAX_UPLOAD_BYTES = 4 * 1024 * 1024

def create_app():
    # The page and the API share an origin, so no CORS setup is needed.
    # On Vercel, public/ is served by the CDN; locally Flask serves it.
    app = Flask(__name__, static_folder=PUBLIC_DIR, static_url_path="")
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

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

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify({"status": "error", "message": "The photo is too large. The limit is 4 MB."}), 413

    # Register blueprints with prefix for better versioning/grouping
    app.register_blueprint(sudoku_bp, url_prefix="/api/sudoku")

    return app

if __name__ == "__main__":
    app = create_app()
    # In production, use a proper WSGI server like gunicorn
    # The debugger can run code, so it stays off unless FLASK_DEBUG=1
    debug = os.environ.get("FLASK_DEBUG", "0").lower() in ("1", "true")
    app.run(host="0.0.0.0", port=5000, debug=debug)
