from __future__ import annotations

import base64
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import joblib
import numpy as np
from skimage.feature import hog


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "feature_fusion"
    / "best_feature_fusion_svm.joblib"
)

WINDOW_TITLE = "FlowerVision | Flower Classifier"
PREVIEW_MAX_SIZE = (440, 340)


def read_image(path: str) -> np.ndarray:
    """Read an image safely, including paths containing non-ASCII characters."""
    raw = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The selected file could not be read as an image.")
    return image


def extract_inference_features(image_bgr: np.ndarray) -> dict[str, np.ndarray]:
    """
    Reproduce the feature extraction settings used to create flower_features.npz.

    Dataset image: 128x128, BGR, INTER_AREA
    Flattened pixels: additional 32x32 resize, float32, divided by 255
    Color histogram: 16 bins per BGR channel, L2-normalized
    HOG: 9 orientations, 8x8 pixels/cell, 2x2 cells/block, L2-Hys
    """
    image_128 = cv2.resize(
        image_bgr, (128, 128), interpolation=cv2.INTER_AREA
    )

    image_32 = cv2.resize(
        image_128, (32, 32), interpolation=cv2.INTER_AREA
    )
    x_flat = image_32.astype(np.float32).flatten() / 255.0

    color_parts = []
    for channel in range(3):
        hist = cv2.calcHist(
            [image_128], [channel], None, [16], [0, 256]
        )
        hist = cv2.normalize(hist, hist).flatten()
        color_parts.append(hist.astype(np.float32))
    x_color = np.concatenate(color_parts).astype(np.float32)

    gray = cv2.cvtColor(image_128, cv2.COLOR_BGR2GRAY)
    x_hog = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)

    return {
        "X_flat": x_flat,
        "X_color": x_color,
        "X_hog": x_hog,
    }


class FlowerVisionApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title(WINDOW_TITLE)
        self.root.geometry("1000x700")
        self.root.minsize(850, 620)
        self.root.configure(bg="#f3f6fb")

        self.model_bundle = None
        self.preview_photo = None
        self.selected_path = None

        self._configure_style()
        self._build_layout()
        self._load_model()

    def _configure_style(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(
            "Main.TButton",
            font=("Segoe UI", 11, "bold"),
            padding=(16, 10),
            background="#1769aa",
            foreground="white",
        )
        style.map(
            "Main.TButton",
            background=[("active", "#0f568f"), ("disabled", "#aab8c5")],
            foreground=[("disabled", "#edf1f5")],
        )
        style.configure(
            "Secondary.TButton",
            font=("Segoe UI", 10),
            padding=(12, 8),
        )
        style.configure(
            "Treeview",
            font=("Segoe UI", 10),
            rowheight=28,
        )
        style.configure(
            "Treeview.Heading",
            font=("Segoe UI", 10, "bold"),
        )

    def _build_layout(self) -> None:
        header = tk.Frame(self.root, bg="#123456", height=105)
        header.pack(fill="x")
        header.pack_propagate(False)

        tk.Label(
            header,
            text="FlowerVision",
            font=("Segoe UI", 27, "bold"),
            fg="white",
            bg="#123456",
        ).pack(anchor="w", padx=28, pady=(17, 0))

        tk.Label(
            header,
            text="Computer Vision | Five-Flower Image Classification",
            font=("Segoe UI", 11),
            fg="#d9e8f5",
            bg="#123456",
        ).pack(anchor="w", padx=30, pady=(2, 0))

        main = tk.Frame(self.root, bg="#f3f6fb")
        main.pack(fill="both", expand=True, padx=22, pady=20)

        left = tk.Frame(main, bg="white", highlightbackground="#d9e1ea",
                        highlightthickness=1)
        left.pack(side="left", fill="both", expand=True, padx=(0, 10))

        right = tk.Frame(main, bg="white", highlightbackground="#d9e1ea",
                         highlightthickness=1, width=390)
        right.pack(side="right", fill="both", padx=(10, 0))
        right.pack_propagate(False)

        tk.Label(
            left,
            text="Input Image",
            font=("Segoe UI", 16, "bold"),
            fg="#18324b",
            bg="white",
        ).pack(anchor="w", padx=20, pady=(18, 8))

        self.preview_label = tk.Label(
            left,
            text="Choose a flower image to begin",
            font=("Segoe UI", 12),
            fg="#728196",
            bg="#eef3f8",
            width=54,
            height=18,
            relief="flat",
        )
        self.preview_label.pack(fill="both", expand=True, padx=20, pady=8)

        self.path_label = tk.Label(
            left,
            text="No image selected",
            font=("Segoe UI", 9),
            fg="#68798b",
            bg="white",
            anchor="w",
            wraplength=500,
        )
        self.path_label.pack(fill="x", padx=20, pady=(4, 10))

        button_row = tk.Frame(left, bg="white")
        button_row.pack(fill="x", padx=20, pady=(0, 20))

        self.choose_button = ttk.Button(
            button_row,
            text="Choose Image",
            style="Main.TButton",
            command=self.choose_image,
        )
        self.choose_button.pack(side="left")

        self.classify_button = ttk.Button(
            button_row,
            text="Classify Flower",
            style="Main.TButton",
            command=self.classify_image,
            state="disabled",
        )
        self.classify_button.pack(side="left", padx=10)

        ttk.Button(
            button_row,
            text="Clear",
            style="Secondary.TButton",
            command=self.clear_image,
        ).pack(side="right")

        tk.Label(
            right,
            text="Prediction",
            font=("Segoe UI", 16, "bold"),
            fg="#18324b",
            bg="white",
        ).pack(anchor="w", padx=20, pady=(18, 12))

        self.result_card = tk.Frame(right, bg="#eaf3fb")
        self.result_card.pack(fill="x", padx=18, pady=(0, 16))

        self.prediction_label = tk.Label(
            self.result_card,
            text="Waiting for an image",
            font=("Segoe UI", 21, "bold"),
            fg="#1769aa",
            bg="#eaf3fb",
            wraplength=320,
        )
        self.prediction_label.pack(padx=12, pady=(18, 6))

        self.status_label = tk.Label(
            self.result_card,
            text="Select an image, then click Classify Flower.",
            font=("Segoe UI", 9),
            fg="#52677b",
            bg="#eaf3fb",
            wraplength=320,
        )
        self.status_label.pack(padx=12, pady=(0, 16))

        tk.Label(
            right,
            text="SVM Decision Scores",
            font=("Segoe UI", 12, "bold"),
            fg="#18324b",
            bg="white",
        ).pack(anchor="w", padx=20, pady=(2, 4))

        tk.Label(
            right,
            text="Raw model scores — these are not probabilities.",
            font=("Segoe UI", 9),
            fg="#728196",
            bg="white",
            wraplength=340,
        ).pack(anchor="w", padx=20, pady=(0, 8))

        self.score_table = ttk.Treeview(
            right,
            columns=("flower", "score"),
            show="headings",
            height=6,
        )
        self.score_table.heading("flower", text="Flower")
        self.score_table.heading("score", text="Decision score")
        self.score_table.column("flower", width=170, anchor="w")
        self.score_table.column("score", width=130, anchor="center")
        self.score_table.pack(fill="x", padx=18, pady=(0, 16))

        self.model_status = tk.Label(
            self.root,
            text="Loading model...",
            font=("Segoe UI", 9),
            fg="#60758a",
            bg="#f3f6fb",
            anchor="w",
        )
        self.model_status.pack(fill="x", padx=26, pady=(0, 10))

    def _load_model(self) -> None:
        try:
            if not MODEL_PATH.exists():
                raise FileNotFoundError(
                    f"Model file was not found:\n{MODEL_PATH}\n\n"
                    "Run src\\feature_fusion.py first."
                )

            self.model_bundle = joblib.load(MODEL_PATH)

            required_bundle_keys = {
                "feature_keys", "scalers", "block_weights", "classifier"
            }
            missing = required_bundle_keys - set(self.model_bundle)
            if missing:
                raise ValueError(
                    f"The saved model bundle is missing: {sorted(missing)}"
                )

            self.model_status.config(
                text="Model loaded successfully | SVM (RBF) | Pixels + Color + HOG",
                fg="#187344",
            )
        except Exception as exc:
            self.model_status.config(
                text="Model could not be loaded. See the error message.",
                fg="#b42318",
            )
            messagebox.showerror("Model Loading Error", str(exc))

    def choose_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Select a flower image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return

        try:
            image = read_image(path)
            self._show_preview(image)
            self.selected_path = path
            self.path_label.config(text=path)
            self.prediction_label.config(
                text="Ready to classify",
                fg="#1769aa",
            )
            self.status_label.config(
                text="Image loaded. Click Classify Flower."
            )
            for item in self.score_table.get_children():
                self.score_table.delete(item)

            if self.model_bundle is not None:
                self.classify_button.config(state="normal")
        except Exception as exc:
            messagebox.showerror("Image Error", str(exc))

    def _show_preview(self, image_bgr: np.ndarray) -> None:
        max_width, max_height = PREVIEW_MAX_SIZE
        height, width = image_bgr.shape[:2]
        scale = min(max_width / width, max_height / height, 1.0)
        new_size = (max(1, int(width * scale)), max(1, int(height * scale)))

        preview = cv2.resize(
            image_bgr, new_size, interpolation=cv2.INTER_AREA
        )
        success, encoded = cv2.imencode(".png", preview)
        if not success:
            raise ValueError("Could not prepare the image preview.")

        image_data = base64.b64encode(encoded.tobytes()).decode("ascii")
        self.preview_photo = tk.PhotoImage(data=image_data)
        self.preview_label.config(image=self.preview_photo, text="")

    def classify_image(self) -> None:
        if self.model_bundle is None:
            messagebox.showerror(
                "Model Not Available",
                "The trained model could not be loaded.",
            )
            return
        if not self.selected_path:
            messagebox.showinfo("Choose an Image", "Choose an image first.")
            return

        try:
            image = read_image(self.selected_path)
            features = extract_inference_features(image)

            feature_keys = self.model_bundle["feature_keys"]
            scalers = self.model_bundle["scalers"]
            block_weights = self.model_bundle["block_weights"]

            transformed_blocks = []
            for key in feature_keys:
                if key not in features:
                    raise ValueError(
                        f"No inference feature extractor is available for {key}."
                    )

                row = features[key].reshape(1, -1)
                expected_features = int(scalers[key].n_features_in_)
                if row.shape[1] != expected_features:
                    raise ValueError(
                        f"Feature size mismatch for {key}: "
                        f"expected {expected_features}, got {row.shape[1]}."
                    )

                scaled = scalers[key].transform(row)
                transformed_blocks.append(
                    scaled / float(block_weights[key])
                )

            X_image = np.concatenate(
                transformed_blocks, axis=1
            ).astype(np.float32)

            classifier = self.model_bundle["classifier"]
            prediction = classifier.predict(X_image)[0]
            decision_scores = np.asarray(
                classifier.decision_function(X_image)
            )

            classes = classifier.classes_
            if decision_scores.ndim == 1:
                decision_scores = decision_scores.reshape(1, -1)

            scores = decision_scores[0]
            if len(scores) != len(classes):
                raise ValueError(
                    "The model returned decision scores in an unexpected format."
                )

            ranked = sorted(
                zip(classes, scores),
                key=lambda item: float(item[1]),
                reverse=True,
            )

            display_name = str(prediction).replace("_", " ").title()
            self.prediction_label.config(
                text=display_name,
                fg="#187344",
            )
            self.status_label.config(
                text="Predicted flower class by the trained SVM model."
            )

            for item in self.score_table.get_children():
                self.score_table.delete(item)

            for flower, score in ranked:
                self.score_table.insert(
                    "",
                    "end",
                    values=(str(flower).title(), f"{float(score):.4f}"),
                )

        except Exception as exc:
            messagebox.showerror("Classification Error", str(exc))

    def clear_image(self) -> None:
        self.selected_path = None
        self.preview_photo = None
        self.preview_label.config(
            image="",
            text="Choose a flower image to begin",
        )
        self.path_label.config(text="No image selected")
        self.prediction_label.config(
            text="Waiting for an image",
            fg="#1769aa",
        )
        self.status_label.config(
            text="Select an image, then click Classify Flower."
        )
        for item in self.score_table.get_children():
            self.score_table.delete(item)
        self.classify_button.config(state="disabled")


def main() -> None:
    root = tk.Tk()
    FlowerVisionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
