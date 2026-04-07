"""Image loading and processing for Flowing Pixels - High Performance Grid Version"""
import os
import numpy as np
from typing import Optional, Tuple

# Try to import PIL for image loading
try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    print("Warning: PIL/Pillow not available. Install with: pip install Pillow")

# Try to import tkinter for file dialog
try:
    import tkinter as tk
    from tkinter import filedialog
    TKINTER_AVAILABLE = True
except ImportError:
    TKINTER_AVAILABLE = False
    print("Warning: tkinter not available. Image import will use console input.")


def select_image_file() -> Optional[str]:
    """Open file dialog to select an image file"""
    if TKINTER_AVAILABLE:
        root = tk.Tk()
        root.withdraw()
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp"),
                ("PNG files", "*.png"),
                ("JPEG files", "*.jpg *.jpeg"),
                ("All files", "*.*")
            ]
        )
        root.destroy()
        return file_path if file_path else None
    else:
        file_path = input("Enter path to image file: ").strip().strip('"')
        if os.path.exists(file_path):
            return file_path
        else:
            print(f"File not found: {file_path}")
            return None


def load_image_as_grid(image_path: str, target_width: int, target_height: int) -> Optional[Tuple[np.ndarray, int, int]]:
    """
    Load an image and convert it to a NumPy grid for high-performance rendering.
    
    Args:
        image_path: Path to the image file
        target_width: Target grid width
        target_height: Target grid height
    
    Returns:
        Tuple of (color_grid, original_width, original_height) or None if failed
        color_grid is (height, width, 3) RGB array
    """
    if not PIL_AVAILABLE:
        print("Error: PIL/Pillow is required for image loading. Install with: pip install Pillow")
        return None
    
    try:
        # Load image
        img = Image.open(image_path)
        original_width, original_height = img.size
        
        # Convert to RGB if necessary
        if img.mode != 'RGB':
            rgb_img = Image.new('RGB', img.size, (255, 255, 255))
            if img.mode == 'RGBA':
                rgb_img.paste(img, mask=img.split()[3])
            else:
                rgb_img.paste(img)
            img = rgb_img
        
        # Resize to target grid size
        img = img.resize((target_width, target_height), Image.Resampling.LANCZOS)
        
        # Convert to NumPy array
        pixel_data = np.array(img, dtype=np.uint8)
        
        # Convert from (height, width, 3) to proper format
        color_grid = pixel_data.copy()
        
        print(f"Loaded image: {original_width}x{original_height} -> {target_width}x{target_height} grid ({target_width * target_height} pixels)")
        
        return (color_grid, original_width, original_height)
        
    except Exception as e:
        print(f"Error loading image: {e}")
        return None
