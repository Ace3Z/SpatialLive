"""Stand-in for the segmentation server that needs no GPU: same API, always answers with the chair example.

Run: pip install fastapi "uvicorn[standard]" python-multipart pillow numpy opencv-python-headless
     uvicorn server.mock:app --port 8000
"""

from server.app import create_app

app = create_app(mock=True)
