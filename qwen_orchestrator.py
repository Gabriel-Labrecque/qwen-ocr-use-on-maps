import os
import time
import json
import requests
import logging
import base64
import cv2
import numpy as np

# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Config
INPUT_DIR = "/input"
OUTPUT_DIR = "/output"
OLLAMA_API = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen2.5vl:7b"


def wait_for_engine():
    """Wait for the Ollama background process to be fully ready."""
    logger.info("Checking if Qwen engine is awake...")
    while True:
        try:
            response = requests.get("http://localhost:11434/")
            if response.status_code == 200:
                logger.info("Engine ready!")
                break
        except:
            time.sleep(2)

def remove_transparency(img):
    # Check if the image has an alpha channel (4 channels: BGRA)
    if img.shape[2] == 4:
        # Separate the alpha channel from the BGR channels
        bgr = img[:, :, :3]
        alpha = img[:, :, 3] / 255.0  # Normalize to 0.0 - 1.0

        # Create a solid white background of the same size
        white_bg = np.ones_like(bgr, dtype=np.uint8) * 255

        # Formula: result = image * alpha + background * (1 - alpha)
        # We use alpha[:, :, np.newaxis] to make it 3D so it matches the BGR channels
        alpha_3d = alpha[:, :, np.newaxis]
        out = (bgr * alpha_3d + white_bg * (1 - alpha_3d)).astype(np.uint8)
        return out

    return img  # Return as is if no alpha channel exists


def get_processed_b64(input_path):
    # 1. Load the image with OpenCV (IMREAD_UNCHANGED keeps the Alpha channel)
    img = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)

    if img is None:
        raise ValueError(f"Could not open image at {input_path}")

    # 2. Apply your transparency removal
    # (Using the function we discussed previously)
    processed_img = remove_transparency(img)

    # 3. Encode the processed image back to a PNG/JPG buffer in memory
    # We use .png to maintain quality, but .jpg is smaller if speed is an issue
    success, buffer = cv2.imencode('.png', processed_img)

    if not success:
        raise ValueError("Could not encode image to memory")

    # 4. Convert that buffer into the Base64 string for the Ollama API
    b64_data = base64.b64encode(buffer).decode('utf-8')

    return b64_data

def process_and_destroy(filename):
    """The core logic: Encode, Treat, Save, and Delete the original."""
    input_path = os.path.join(INPUT_DIR, filename)
    output_path = os.path.join(OUTPUT_DIR, f"{os.path.splitext(filename)[0]}.geojson")

    logger.info(f"Consuming: {filename}")

    try:
        b64_data = get_processed_b64(input_path)

        # 2. Prepare Request with Base64 data
        payload = {
            "model": MODEL_NAME,
            "messages": [{
                "role": "user",
                "content": "Extract text and coordinates. Return valid GeoJSON.",
                "images": [b64_data]  # Pass the data string, not the path
            }],
            "stream": False,
            "format": "json"
        }

        # 3. Call the Model
        start_time = time.time()
        response = requests.post(OLLAMA_API, json=payload, timeout=600)

        # Log the actual error message from Ollama if it fails
        if response.status_code != 200:
            logger.error(f"Ollama Error ({response.status_code}): {response.text}")
            response.raise_for_status()

        # 4. Save Output
        result = response.json()
        content = result.get('message', {}).get('content', '')

        with open(output_path, 'w') as f:
            f.write(content)

        elapsed = time.time() - start_time
        logger.info(f"Success! Processed in {elapsed:.2f}s.")

        # 5. DESTROY (Remove from input)
        os.remove(input_path)
        logger.info(f"Deleted source: {filename}")

    except Exception as e:
        logger.error(f"Failed to process {filename}: {e}")
        logger.info("Sleeping 5s before retrying...")
        time.sleep(5)


def main():
    wait_for_engine()
    logger.info(f"Watcher active on {INPUT_DIR}. Waiting for images...")

    while True:
        # Get list of images
        files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

        if not files:
            time.sleep(3)  # Low-impact sleep when idle
            continue

        for f in files:
            process_and_destroy(f)

if __name__ == "__main__":
    main()