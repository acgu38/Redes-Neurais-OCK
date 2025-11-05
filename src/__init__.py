from flask import Flask

def create_app():
    app = Flask(__name__)

    @app.route('/')
    def index():
        return {'message': 'Hello from containerized Flask app'}

    return app
