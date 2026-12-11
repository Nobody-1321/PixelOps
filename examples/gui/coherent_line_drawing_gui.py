from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2 as cv
import numpy as np
from pixelops.io import imread
from pixelops.filtering.spatial.etf import compute_etf
from pixelops.filtering.spatial.fdog import apply_fdog

WINDOW_NAME = "Coherent Lines Tuner"
IMAGE_DIR = Path(__file__).resolve().parents[2] / "data" / "img"

img_gray = None
cached_etf = None
trackbars_ready = False


def choose_image():
    root = tk.Tk()
    root.withdraw()
    selected = filedialog.askopenfilename(
        parent=root,
        title="Choose an image",
        initialdir=str(IMAGE_DIR),
        initialfile="sydneyNO.jpg",
        filetypes=[
            ("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"),
            ("All files", "*.*"),
        ],
    )
    root.destroy()
    return Path(selected) if selected else None


def load_image(path):
    global img_gray, cached_etf

    image = imread(str(path), mode="gray")
    image = cv.resize(
        image,
        (max(1, image.shape[1] // 2), max(1, image.shape[0] // 2)),
        interpolation=cv.INTER_AREA,
    )

    print(f"Precalculating ETF for {path.name}...")
    etf = compute_etf(image, r=5, iterations=3)
    img_gray = image.copy()
    cached_etf = etf
    print("ETF ready.")


def update_gui(val):
    """
    Callback que se ejecuta cada vez que mueves un deslizador.
    Lee los valores actuales y aplica solo el FDoG usando el ETF en caché.
    """
    if cached_etf is None or not trackbars_ready:
        return

    # 1. Leer los valores de los trackbars
    # OpenCV solo acepta enteros, así que dividimos para obtener flotantes
    fdog_iter = cv.getTrackbarPos('FDoG Iter', WINDOW_NAME)
    sigma_m   = cv.getTrackbarPos('Sigma M (x10)', WINDOW_NAME) / 10.0
    sigma_c   = cv.getTrackbarPos('Sigma C (x10)', WINDOW_NAME) / 10.0
    rho       = cv.getTrackbarPos('Rho (x100)', WINDOW_NAME) / 100.0
    tau       = cv.getTrackbarPos('Tau (x100)', WINDOW_NAME) / 100.0

    # Evitar ceros que rompan la matemática
    sigma_m = max(0.1, sigma_m)
    sigma_c = max(0.1, sigma_c)
    fdog_iter = max(1, fdog_iter)

    # 2. Ejecutar el bucle FDoG iterativo
    current_img = img_gray.copy()
    line_map = None
    
    for i in range(fdog_iter):
        if i > 0:
            current_img = cv.GaussianBlur(current_img, (3, 3), 0)
            
        line_map = apply_fdog(current_img, cached_etf, sigma_m, sigma_c, rho, tau)
        
        if i < fdog_iter - 1:
            current_img = np.where(line_map == 0, 0, img_gray)

    # 3. Mostrar el resultado
    cv.imshow(WINDOW_NAME, line_map)

def main():
    global trackbars_ready

    image_path = choose_image()
    if image_path is None:
        return
    try:
        load_image(image_path)
    except (OSError, ValueError) as error:
        messagebox.showerror("Could not load image", str(error))
        return

    cv.namedWindow(WINDOW_NAME, cv.WINDOW_NORMAL)
    cv.resizeWindow(WINDOW_NAME, 800, 600)

    cv.createTrackbar('FDoG Iter', WINDOW_NAME, 2, 10, update_gui)
    cv.createTrackbar('Sigma M (x10)', WINDOW_NAME, 59, 100, update_gui)
    cv.createTrackbar('Sigma C (x10)', WINDOW_NAME, 6, 50, update_gui)
    cv.createTrackbar('Rho (x100)', WINDOW_NAME, 99, 100, update_gui)
    cv.createTrackbar('Tau (x100)', WINDOW_NAME, 90, 100, update_gui)

    trackbars_ready = True
    update_gui(0)
    print("Press O to choose another image, or ESC to exit.")

    while True:
        k = cv.waitKey(1) & 0xFF
        if k in (ord("o"), ord("O")):
            selected = choose_image()
            if selected is not None:
                try:
                    load_image(selected)
                except (OSError, ValueError) as error:
                    messagebox.showerror(
                        "Could not load image", str(error)
                    )
                else:
                    update_gui(0)
        if k == 27:
            break

    cv.destroyAllWindows()

if __name__ == "__main__":
    main()