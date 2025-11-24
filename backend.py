import os
import io
import json
from typing import Optional
from flask import Flask, request, jsonify
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image as keras_image
from tensorflow.keras.applications.inception_v3 import preprocess_input
from tensorflow.keras.preprocessing.text import tokenizer_from_json

# -------- CONFIG: UPDATED PATHS TO BE RELATIVE TO THE SCRIPT --------
# Assuming the 'artifacts' folder is now in the same directory as backend.py
ENCODER_PATH = "artifacts/checkpoints/encoder_best.keras"
DECODER_PATH = "artifacts/checkpoints/decoder_best.keras"
TOKENIZER_PATH = "artifacts/tokenizer.json"

HOST = "127.0.0.1"
PORT = int(os.environ.get("PORT", 5004))
DEBUG = bool(os.environ.get("DEBUG", False))

# Try to import custom layers if user provided them in model_utils.py
try:
    from model_utils import AttentiveDecoder, BahdanauAttention  # type: ignore
    CUSTOM_OBJECTS = {"AttentiveDecoder": AttentiveDecoder, "BahdanauAttention": BahdanauAttention}
except Exception:
    CUSTOM_OBJECTS = {}


def assert_paths():
    for p in (ENCODER_PATH, DECODER_PATH, TOKENIZER_PATH):
        # We no longer need os.path.expanduser since the paths are relative
        if not os.path.exists(p):
            raise FileNotFoundError(f"Required file not found: {p}. Ensure it's in the correct relative path.")


class CaptionModel:
    def __init__(self, encoder_path: str, decoder_path: str, tokenizer_path: str):
        # We call assert_paths() here to check if the files exist
        # This will now check the relative paths defined above
        assert_paths() 
        self.encoder = None
        self.decoder_model = None
        self.tok = None
        self.MAX_LEN = None
        self.load(encoder_path, decoder_path, tokenizer_path)

    def load(self, encoder_path: str, decoder_path: str, tokenizer_path: str):
        print("Loading encoder...")
        self.encoder = load_model(encoder_path, compile=False)

        print("Loading tokenizer...")
        with open(tokenizer_path, "r") as f:
            self.tok = tokenizer_from_json(json.load(f))

        print("Loading decoder (may need custom layer definitions)...")
        try:
            self.decoder_model = load_model(decoder_path, custom_objects=CUSTOM_OBJECTS, compile=False)
        except Exception as e:
            raise RuntimeError(
                "Failed to load decoder. If you used custom layers (AttentiveDecoder/BahdanauAttention), "
                "create a file `model_utils.py` next to this script exporting them. Original error: " + str(e)
            )

        # Infer MAX_LEN if possible
        try:
            # Assuming decoder_model.inputs[1] is the sequence input of shape (batch, T-1)
            T_minus_1 = int(self.decoder_model.inputs[1].shape[-1])
            self.MAX_LEN = T_minus_1 + 1
            print("Inferred MAX_LEN:", self.MAX_LEN)
        except Exception:
            # Fallback if inference fails (e.g., if input shape is None)
            self.MAX_LEN = int(os.environ.get("MAX_LEN", 34)) 
            print("Could not infer MAX_LEN. Using fallback:", self.MAX_LEN)

        print("Model loaded ✅")

    def preprocess_image(self, img_bytes: bytes):
        img = keras_image.load_img(io.BytesIO(img_bytes), target_size=(299, 299))
        x = keras_image.img_to_array(img)[None, ...]
        x = preprocess_input(x)
        return x

    def generate_caption(self, img_path: Optional[str] = None, img_bytes: Optional[bytes] = None) -> str:
        if img_path is None and img_bytes is None:
            raise ValueError("Provide img_path or img_bytes")

        start_id = self.tok.word_index.get("<start>", 0)
        end_id = self.tok.word_index.get("<end>", 0)

        if img_bytes is not None:
            x = self.preprocess_image(img_bytes)
        else:
            img = keras_image.load_img(img_path, target_size=(299, 299))
            x = keras_image.img_to_array(img)[None, ...]
            x = preprocess_input(x)

        feat = self.encoder(x).numpy()
        # InceptionV3 encoder output might be (1, 64, 2048) or similar depending on pooling/flatteting
        # If it's 3D, reshape for the attention layer if needed
        if feat.ndim == 3 and feat.shape[1] == 64: 
            feat = feat.reshape(1, 8, 8, feat.shape[-1])


        seq = np.zeros((1, self.MAX_LEN - 1), dtype="int32")
        seq[0, 0] = start_id
        generated = [start_id]

        # Beam search or other techniques could be used here for better results
        # This implementation uses greedy search (argmax)
        for t in range(self.MAX_LEN - 1):
            preds = self.decoder_model.predict([feat, seq], verbose=0)
            next_id = int(np.argmax(preds[0, t, :]))
            if next_id in (0, end_id):
                break
            generated.append(next_id)
            if t + 1 < self.MAX_LEN - 1:
                seq[0, t + 1] = next_id

        words = [self.tok.index_word.get(i, "<unk>") for i in generated if i not in (0, start_id, end_id)]
        return " ".join(words)


# Flask app
app = Flask(__name__)
_model: Optional[CaptionModel] = None


def get_model():
    global _model
    # This ensures the model is loaded only once when the server starts
    if _model is None:
        _model = CaptionModel(ENCODER_PATH, DECODER_PATH, TOKENIZER_PATH)
    return _model

@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Image Caption Generator API is runnning"})

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/generate", methods=["POST"])
def generate():
    if "image" not in request.files:
        return jsonify({"error": "No `image` file in request"}), 400

    f = request.files["image"]
    img_bytes = f.read()

    try:
        model = get_model() # Load the model if not already loaded
        caption = model.generate_caption(img_bytes=img_bytes)
    except Exception as e:
        # Catch any exceptions during model loading or caption generation
        print(f"Error during generation: {e}")
        return jsonify({"error": str(e)}), 500

    return jsonify({"caption": caption})


if __name__ == "__main__":
    # Load model immediately upon startup
    get_model() 
    print(f"Starting backend on http://{HOST}:{PORT}")
    app.run(host=HOST, port=PORT, debug=DEBUG)