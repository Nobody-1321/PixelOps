from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2 as cv
import numpy as np
from PIL import Image, ImageTk

from pixelops.color.reinhard import (
    reinhard_color_transfer,
    reinhard_color_transfer_controlled,
    reinhard_shading_correction,
)


ROOT = Path(__file__).resolve().parents[2]
PREVIEW_MAX_SIDE = 1000
IMAGE_FILE_TYPES = [
    ("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"),
    ("All files", "*.*"),
]


def read_bgr_image(path: Path) -> np.ndarray:
    image = cv.imread(str(path), cv.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Could not read image: {path}")
    return image


def make_preview(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(1.0, PREVIEW_MAX_SIDE / max(height, width))
    if scale == 1.0:
        return image.copy()
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv.resize(image, size, interpolation=cv.INTER_AREA)


class ReinhardGUI(tk.Tk):
    METHODS = {
        "classic": "Classic color transfer",
        "controlled": "Controlled color transfer",
        "shading": "Shading correction",
    }

    def __init__(self) -> None:
        super().__init__()
        self.title("Reinhard Color Transfer")
        self.geometry("1380x820")
        self.minsize(1000, 650)

        self.source_path: Path | None = None
        self.target_path: Path | None = None
        self.source_image: np.ndarray | None = None
        self.target_image: np.ndarray | None = None
        self.source_preview: np.ndarray | None = None
        self.target_preview: np.ndarray | None = None
        self.result_preview: np.ndarray | None = None
        self.preview_photos: dict[str, ImageTk.PhotoImage] = {}
        self.update_job: str | None = None

        self.method = tk.StringVar(value=self.METHODS["classic"])
        self.shading_base = tk.StringVar(value="classic")
        self.alpha_l = tk.DoubleVar(value=0.3)
        self.alpha_ab = tk.DoubleVar(value=0.6)
        self.clip_ratio = tk.DoubleVar(value=3.0)
        self.shading_shift = tk.DoubleVar(value=0.1)
        self.max_scale = tk.DoubleVar(value=1.0)
        self.status = tk.StringVar(value="Choose a source and target image to begin.")

        self._build_ui()
        self._update_parameter_visibility()
        self._load_default_images()

    def _build_ui(self) -> None:
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        controls = ttk.Frame(self, padding=18)
        controls.grid(row=0, column=0, sticky="ns")
        controls.columnconfigure(0, weight=1)

        ttk.Label(
            controls,
            text="Reinhard Lab",
            font=("TkDefaultFont", 18, "bold"),
        ).grid(row=0, column=0, sticky="w")
        ttk.Label(
            controls,
            text="Adjust the transfer and preview the result.",
            wraplength=275,
        ).grid(row=1, column=0, sticky="w", pady=(4, 18))

        self._build_image_picker(controls, "Source image", "source", 2)
        self._build_image_picker(controls, "Target image", "target", 3)

        ttk.Separator(controls).grid(
            row=4, column=0, sticky="ew", pady=16
        )
        ttk.Label(controls, text="Method").grid(row=5, column=0, sticky="w")
        method_picker = ttk.Combobox(
            controls,
            textvariable=self.method,
            values=list(self.METHODS.values()),
            state="readonly",
        )
        method_picker.grid(row=6, column=0, sticky="ew", pady=(5, 12))
        method_picker.bind("<<ComboboxSelected>>", self._method_changed)

        self.controlled_frame = ttk.LabelFrame(
            controls, text="Controlled transfer", padding=10
        )
        self._add_slider(
            self.controlled_frame, "Luminance blend (alpha_L)", self.alpha_l,
            0.0, 1.0, 0.01, 0,
        )
        self._add_slider(
            self.controlled_frame, "Color blend (alpha_ab)", self.alpha_ab,
            0.0, 1.0, 0.01, 1,
        )
        self._add_slider(
            self.controlled_frame, "Maximum std. ratio", self.clip_ratio,
            1.0, 10.0, 0.1, 2,
        )

        self.shading_frame = ttk.LabelFrame(
            controls, text="Shading correction", padding=10
        )
        ttk.Label(self.shading_frame, text="Base color transfer").grid(
            row=0, column=0, sticky="w"
        )
        base_picker = ttk.Combobox(
            self.shading_frame,
            textvariable=self.shading_base,
            values=("classic", "controlled"),
            state="readonly",
        )
        base_picker.grid(row=1, column=0, sticky="ew", pady=(4, 8))
        base_picker.bind("<<ComboboxSelected>>", self._base_changed)
        self._add_slider(
            self.shading_frame, "Shading blend", self.shading_shift,
            0.0, 1.0, 0.01, 2,
        )
        self._add_slider(
            self.shading_frame, "Maximum luminance scale", self.max_scale,
            0.1, 5.0, 0.1, 3,
        )

        self.save_button = ttk.Button(
            controls,
            text="Save full-resolution result",
            command=self._save_result,
        )
        self.save_button.grid(row=10, column=0, sticky="ew", pady=(18, 8))
        ttk.Label(
            controls,
            text="Preview is capped at 1000 px. Saving processes the original image.",
            wraplength=275,
        ).grid(row=11, column=0, sticky="w")

        preview_area = ttk.Frame(self, padding=(8, 18, 18, 12))
        preview_area.grid(row=0, column=1, sticky="nsew")
        preview_area.rowconfigure(1, weight=1)
        for column in range(3):
            preview_area.columnconfigure(column, weight=1, uniform="preview")

        self.preview_labels: dict[str, ttk.Label] = {}
        for column, (key, title) in enumerate(
            (("source", "Source"), ("target", "Target"), ("result", "Result"))
        ):
            card = ttk.LabelFrame(preview_area, text=title, padding=8)
            card.grid(
                row=0, column=column, rowspan=2, sticky="nsew",
                padx=(0 if column == 0 else 8, 0),
            )
            card.rowconfigure(0, weight=1)
            card.columnconfigure(0, weight=1)
            image_label = ttk.Label(
                card, text="Choose an image", anchor="center"
            )
            image_label.grid(row=0, column=0, sticky="nsew")
            image_label.bind("<Configure>", self._render_previews)
            self.preview_labels[key] = image_label

        status_bar = ttk.Label(
            self, textvariable=self.status, anchor="w", padding=(12, 6)
        )
        status_bar.grid(row=1, column=0, columnspan=2, sticky="ew")
        self.rowconfigure(1, weight=0)

    def _build_image_picker(
        self, parent: ttk.Frame, title: str, kind: str, row: int
    ) -> None:
        frame = ttk.LabelFrame(parent, text=title, padding=8)
        frame.grid(row=row, column=0, sticky="ew", pady=(0, 8))
        frame.columnconfigure(0, weight=1)
        path_label = ttk.Label(
            frame, text="No image selected", wraplength=245, anchor="w"
        )
        path_label.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        setattr(self, f"{kind}_path_label", path_label)
        ttk.Button(
            frame,
            text="Browse...",
            command=lambda: self._choose_image(kind),
        ).grid(row=1, column=0, sticky="ew")

    def _add_slider(
        self,
        parent: ttk.LabelFrame,
        title: str,
        variable: tk.DoubleVar,
        start: float,
        end: float,
        resolution: float,
        row: int,
    ) -> None:
        parent.columnconfigure(0, weight=1)
        header = ttk.Frame(parent)
        header.grid(row=row * 2, column=0, sticky="ew", pady=(5, 0))
        header.columnconfigure(0, weight=1)
        ttk.Label(header, text=title).grid(row=0, column=0, sticky="w")
        value_label = ttk.Label(header, width=5, anchor="e")
        value_label.grid(row=0, column=1, sticky="e")

        def update_value(value: str) -> None:
            value_label.configure(text=f"{float(value):.2f}")
            self._schedule_preview()

        scale = tk.Scale(
            parent,
            variable=variable,
            from_=start,
            to=end,
            resolution=resolution,
            orient="horizontal",
            showvalue=False,
            command=update_value,
            highlightthickness=0,
            bd=0,
        )
        scale.grid(row=row * 2 + 1, column=0, sticky="ew")
        value_label.configure(text=f"{variable.get():.2f}")

    def _load_default_images(self) -> None:
        defaults = (
            ("source", ROOT / "data" / "img" / "Ailandscaper.webp"),
            ("target", ROOT / "data" / "img" / "ai-image-space.jpg"),
        )
        for kind, path in defaults:
            if path.is_file():
                self._set_image(kind, path)
        self._refresh_previews()

    def _choose_image(self, kind: str) -> None:
        path = filedialog.askopenfilename(
            title=f"Choose {kind} image",
            filetypes=IMAGE_FILE_TYPES,
        )
        if not path:
            return
        try:
            self._set_image(kind, Path(path))
        except OSError as error:
            messagebox.showerror("Could not load image", str(error), parent=self)
            return
        self._schedule_preview()

    def _set_image(self, kind: str, path: Path) -> None:
        image = read_bgr_image(path)
        if kind == "source":
            self.source_path = path
            self.source_image = image
            self.source_preview = make_preview(image)
            self.source_path_label.configure(text=path.name)
        else:
            self.target_path = path
            self.target_image = image
            self.target_preview = make_preview(image)
            self.target_path_label.configure(text=path.name)

    def _method_changed(self, _event: tk.Event) -> None:
        self._update_parameter_visibility()
        self._schedule_preview()

    def _base_changed(self, _event: tk.Event) -> None:
        self._update_parameter_visibility()
        self._schedule_preview()

    def _update_parameter_visibility(self) -> None:
        method = self.method.get()
        method_key = next(
            key for key, label in self.METHODS.items() if label == method
        )
        if method_key == "controlled" or (
            method_key == "shading" and self.shading_base.get() == "controlled"
        ):
            self.controlled_frame.grid(
                row=7, column=0, sticky="ew", pady=(0, 8)
            )
        else:
            self.controlled_frame.grid_remove()

        if method == "shading":
            self.shading_frame.grid(
                row=8, column=0, sticky="ew", pady=(0, 8)
            )
        else:
            self.shading_frame.grid_remove()

    def _schedule_preview(self) -> None:
        if self.update_job is not None:
            self.after_cancel(self.update_job)
        self.update_job = self.after(120, self._refresh_previews)

    def _run_transfer(
        self, source: np.ndarray, target: np.ndarray, method: str
    ) -> np.ndarray:
        if method == "controlled":
            return reinhard_color_transfer_controlled(
                source,
                target,
                alpha_L=self.alpha_l.get(),
                alpha_ab=self.alpha_ab.get(),
                clip_ratio=self.clip_ratio.get(),
            )
        return reinhard_color_transfer(source, target)

    def _calculate_result(
        self, source: np.ndarray, target: np.ndarray
    ) -> np.ndarray:
        method = next(
            key for key, label in self.METHODS.items()
            if label == self.method.get()
        )
        if method != "shading":
            return self._run_transfer(source, target, method)

        transfer_method = self.shading_base.get()
        transferred = self._run_transfer(source, target, transfer_method)
        target_for_shading = cv.resize(
            target,
            (source.shape[1], source.shape[0]),
            interpolation=cv.INTER_AREA,
        )
        return reinhard_shading_correction(
            source,
            transferred,
            target_for_shading,
            shading_shift=self.shading_shift.get(),
            max_scale=self.max_scale.get(),
        )

    def _refresh_previews(self, _event: tk.Event | None = None) -> None:
        self.update_job = None

        if self.source_preview is None or self.target_preview is None:
            self.result_preview = None
            self._render_previews()
            self.status.set("Choose a source and target image to begin.")
            return

        try:
            self.result_preview = self._calculate_result(
                self.source_preview, self.target_preview
            )
        except (ValueError, cv.error, FloatingPointError) as error:
            self.result_preview = None
            self._render_previews()
            self.status.set(f"Preview error: {error}")
            return

        self._render_previews()
        self.status.set(
            f"Preview ready - {self.method.get()}. "
            f"Source: {self.source_image.shape[1]} x {self.source_image.shape[0]} px."
        )

    def _render_previews(self, _event: tk.Event | None = None) -> None:
        self._show_image("source", self.source_preview)
        self._show_image("target", self.target_preview)
        self._show_image("result", self.result_preview)

    def _show_image(self, key: str, image: np.ndarray | None) -> None:
        label = self.preview_labels[key]
        if image is None:
            label.configure(image="", text="Choose an image")
            self.preview_photos.pop(key, None)
            return

        available_width = max(120, label.winfo_width() - 12)
        available_height = max(120, label.winfo_height() - 12)
        height, width = image.shape[:2]
        scale = min(available_width / width, available_height / height)
        display_size = (
            max(1, round(width * scale)),
            max(1, round(height * scale)),
        )
        rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb).resize(
            display_size, Image.Resampling.LANCZOS
        )
        photo = ImageTk.PhotoImage(pil_image)
        self.preview_photos[key] = photo
        label.configure(image=photo, text="")

    def _save_result(self) -> None:
        if self.source_image is None or self.target_image is None:
            messagebox.showinfo(
                "Images required",
                "Choose both a source and a target image first.",
                parent=self,
            )
            return

        path = filedialog.asksaveasfilename(
            title="Save result",
            defaultextension=".png",
            filetypes=(("PNG image", "*.png"), ("JPEG image", "*.jpg")),
        )
        if not path:
            return

        try:
            result = self._calculate_result(
                self.source_image, self.target_image
            )
            if not cv.imwrite(path, result):
                raise OSError(f"Could not save image: {path}")
        except (OSError, ValueError, cv.error, FloatingPointError) as error:
            messagebox.showerror("Could not save result", str(error), parent=self)
            return

        self.status.set(f"Saved full-resolution result: {path}")
        messagebox.showinfo(
            "Result saved", f"Saved full-resolution image to:\n{path}", parent=self
        )


if __name__ == "__main__":
    app = ReinhardGUI()
    app.mainloop()
