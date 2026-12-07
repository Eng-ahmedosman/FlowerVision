from __future__ import annotations

import base64
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import joblib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "deep_learning"
    / "cross_validation"
    / "best_mobilenet_svm_candidate.joblib"
)
PRETRAINED_WEIGHTS_PATH = (
    PROJECT_ROOT
    / "models"
    / "pretrained"
    / "mobilenet_v2-7ebf99e0.pth"
)

WINDOW_TITLE = "FlowerVision | MobileNetV2 Flower Classifier"
PREVIEW_MAX_SIZE = (440, 340)


def read_image(path: str) -> np.ndarray:
    """Read an image safely, including paths containing non-ASCII characters."""
    raw = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The selected file could not be read as an image.")
    return image


def extract_deep_features(
    image_bgr: np.ndarray,
    backbone: torch.nn.Module,
    transform,
    device: torch.device,
) -> np.ndarray:
    """
    Extract the same 2560 MobileNetV2 AVG+MAX features used in Stage 11.
    The input transform and pooling operations match the training extractor.
    """
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image_rgb)
    input_tensor = transform(pil_image).unsqueeze(0).to(device)

    with torch.inference_mode():
        feature_map = backbone(input_tensor)
        avg_features = F.adaptive_avg_pool2d(
            feature_map, output_size=1
        ).flatten(1)
        max_features = F.adaptive_max_pool2d(
            feature_map, output_size=1
        ).flatten(1)
        combined = torch.cat((avg_features, max_features), dim=1)

    features = combined.cpu().numpy().astype(np.float32)
    if features.shape != (1, 2560):
        raise ValueError(
            f"Unexpected MobileNetV2 feature shape: {features.shape}; "
            "expected (1, 2560)."
        )
    return features


class FlowerVisionApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title(WINDOW_TITLE)
        self.root.geometry("1000x700")
        self.root.minsize(850, 620)
        self.root.configure(bg="#f3f6fb")

        self.model_pipeline = None
        self.backbone = None
        self.transform = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
            text="MobileNetV2 + SVM Decision Scores",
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
                    f"MobileNetV2 SVM model was not found:\n{MODEL_PATH}\n\n"
                    "Run Stage 12 model selection and Stage 13 final evaluation first."
                )

            # Load the trained StandardScaler + RBF SVM pipeline.
            self.model_pipeline = joblib.load(MODEL_PATH)

            expected_features = 2560
            actual_features = getattr(
                self.model_pipeline, "n_features_in_", None
            )

            if actual_features != expected_features:
                raise ValueError(
                    "The loaded model does not match the MobileNetV2 AVG+MAX "
                    f"feature format. Expected {expected_features} features, "
                    f"got {actual_features}."
                )

            if not hasattr(self.model_pipeline, "predict") or not hasattr(
                self.model_pipeline, "decision_function"
            ):
                raise TypeError(
                    "The saved model is not a compatible SVM pipeline."
                )

            # Check local pretrained weights.
            if not PRETRAINED_WEIGHTS_PATH.exists():
                raise FileNotFoundError(
                    f"MobileNetV2 weights not found: "
                    f"{PRETRAINED_WEIGHTS_PATH}"
                )

            # Keep exactly the same preprocessing used during training.
            weights = MobileNet_V2_Weights.DEFAULT
            self.transform = weights.transforms()

            # Load MobileNetV2 weights from the project folder.
            backbone_model = mobilenet_v2(weights=None)

            state_dict = torch.load(
                PRETRAINED_WEIGHTS_PATH,
                map_location="cpu",
                weights_only=True,
            )

            backbone_model.load_state_dict(
                state_dict,
                strict=True,
            )

            self.backbone = (
                backbone_model.features.to(self.device).eval()
            )

            # Verify the five flower classes.
            classes = list(self.model_pipeline[-1].classes_)

            if len(classes) != 5:
                raise ValueError(
                    f"Expected 5 flower classes, but the model contains {len(classes)}."
                )

            # Update model status.
            device_label = (
                torch.cuda.get_device_name(0)
                if self.device.type == "cuda"
                else "CPU"
            )

            self.model_status.config(
                text=(
                    "MobileNetV2 + AVG/MAX + RBF SVM loaded | "
                    f"Device: {device_label}"
                ),
                fg="#187344",
            )

        except Exception as exc:
            self.model_pipeline = None
            self.backbone = None
            self.transform = None

            self.model_status.config(
                text="MobileNetV2 model could not be loaded. See the error message.",
                fg="#b42318",
            )

            messagebox.showerror(
                "Model Loading Error",
                str(exc),
            )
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

            if self.model_pipeline is not None and self.backbone is not None:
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
        if (
            self.model_pipeline is None
            or self.backbone is None
            or self.transform is None
        ):
            messagebox.showerror(
                "Model Not Available",
                "The MobileNetV2 model could not be loaded.",
            )
            return

        if not self.selected_path:
            messagebox.showinfo("Choose an Image", "Choose an image first.")
            return

        try:
            image = read_image(self.selected_path)

            # Extract the 2560 AVG+MAX features expected by the saved pipeline.
            X_image = extract_deep_features(
                image,
                self.backbone,
                self.transform,
                self.device,
            )

            prediction = self.model_pipeline.predict(X_image)[0]
            decision_scores = np.asarray(
                self.model_pipeline.decision_function(X_image)
            )

            classes = self.model_pipeline[-1].classes_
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
            device_label = (
                torch.cuda.get_device_name(0)
                if self.device.type == "cuda"
                else "CPU"
            )
            self.status_label.config(
                text=(
                    "Predicted using MobileNetV2 AVG+MAX features + "
                    f"RBF SVM | {device_label}"
                )
            )

            for item in self.score_table.get_children():
                self.score_table.delete(item)

            for flower, score in ranked:
                self.score_table.insert(
                    "",
                    "end",
                    values=(
                        str(flower).replace("_", " ").title(),
                        f"{float(score):.4f}",
                    ),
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
