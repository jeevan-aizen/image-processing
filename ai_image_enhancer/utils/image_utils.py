#!/usr/bin/env python3
"""
Image utility functions for AI Image Enhancer
"""

import cv2
import numpy as np
from PIL import Image
import logging
from typing import Tuple, List, Optional
import os

logger = logging.getLogger(__name__)

def load_image(image_path: str, page_number: int = 1) -> np.ndarray:
    """
    Load image from file path, including PDF files
    
    Args:
        image_path: Path to image file or PDF
        page_number: For PDFs, which page to load (1-based)
        
    Returns:
        Image as numpy array in RGB format
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    # Check if it's a PDF file
    if image_path.lower().endswith('.pdf'):
        try:
            from pdf2image import convert_from_path
            # Convert specified page of PDF to image
            logger.info(f"Converting PDF to image: {image_path} (page {page_number})")
            images = convert_from_path(image_path, first_page=page_number, last_page=page_number, dpi=300)
            if images:
                # Convert PIL image to numpy array
                pil_image = images[0]
                return np.array(pil_image.convert('RGB'))
            else:
                raise ValueError("No pages found in PDF")
        except ImportError:
            raise ValueError("pdf2image is required for PDF processing. Install with: pip install pdf2image")
        except Exception as e:
            raise ValueError(f"Could not convert PDF {image_path}: {e}")
    
    # Try loading with OpenCV first for regular image files
    image = cv2.imread(image_path)
    if image is not None:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Fallback to PIL
    try:
        pil_image = Image.open(image_path)
        return np.array(pil_image.convert('RGB'))
    except Exception as e:
        raise ValueError(f"Could not load image {image_path}: {e}")

def load_pdf_pages(pdf_path: str, max_pages: int = None) -> List[np.ndarray]:
    """
    Load all pages from a PDF file
    
    Args:
        pdf_path: Path to PDF file
        max_pages: Maximum number of pages to load (None for all)
        
    Returns:
        List of images as numpy arrays in RGB format
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    
    if not pdf_path.lower().endswith('.pdf'):
        raise ValueError("File is not a PDF")
    
    try:
        from pdf2image import convert_from_path
        
        # Get total number of pages first
        logger.info(f"Loading all pages from PDF: {pdf_path}")
        
        # Convert all pages
        if max_pages:
            images = convert_from_path(pdf_path, first_page=1, last_page=max_pages, dpi=300)
        else:
            images = convert_from_path(pdf_path, dpi=300)
        
        if not images:
            raise ValueError("No pages found in PDF")
        
        logger.info(f"Found {len(images)} pages in PDF")
        
        # Convert all PIL images to numpy arrays
        result = []
        for i, pil_image in enumerate(images):
            logger.info(f"Converting page {i+1}/{len(images)} to numpy array")
            result.append(np.array(pil_image.convert('RGB')))
        
        return result
        
    except ImportError:
        raise ValueError("pdf2image is required for PDF processing. Install with: pip install pdf2image")
    except Exception as e:
        raise ValueError(f"Could not convert PDF {pdf_path}: {e}")

def save_image(image: np.ndarray, output_path: str, quality: int = 95):
    """
    Save image to file
    
    Args:
        image: Image as numpy array
        output_path: Path to save the image
        quality: JPEG quality (1-100)
    """
    try:
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        if len(image.shape) == 2:
            # Grayscale
            pil_image = Image.fromarray(image, 'L')
        else:
            # RGB
            pil_image = Image.fromarray(image)
        
        # Save with appropriate quality
        if output_path.lower().endswith(('.jpg', '.jpeg')):
            pil_image.save(output_path, quality=quality, optimize=True)
        else:
            pil_image.save(output_path)
            
        logger.info(f"Image saved to: {output_path}")
        
    except Exception as e:
        logger.error(f"Error saving image: {e}")
        raise

def resize_image(image: np.ndarray, target_size: Tuple[int, int], maintain_aspect_ratio: bool = True) -> np.ndarray:
    """
    Resize image to target size
    
    Args:
        image: Input image as numpy array
        target_size: Target (width, height)
        maintain_aspect_ratio: Whether to maintain aspect ratio
        
    Returns:
        Resized image as numpy array
    """
    height, width = image.shape[:2]
    target_width, target_height = target_size
    
    if maintain_aspect_ratio:
        # Calculate scaling factor to maintain aspect ratio
        scale = min(target_width / width, target_height / height)
        new_width = int(width * scale)
        new_height = int(height * scale)
        
        # Resize with aspect ratio maintained
        resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
        
        # Pad to target size if needed
        if new_width != target_width or new_height != target_height:
            # Create black canvas
            if len(image.shape) == 2:
                canvas = np.zeros((target_height, target_width), dtype=image.dtype)
            else:
                canvas = np.zeros((target_height, target_width, image.shape[2]), dtype=image.dtype)
            
            # Center the resized image
            y_offset = (target_height - new_height) // 2
            x_offset = (target_width - new_width) // 2
            
            canvas[y_offset:y_offset + new_height, x_offset:x_offset + new_width] = resized
            return canvas
        else:
            return resized
    else:
        # Resize directly to target size
        return cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)

def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    """
    Convert image to grayscale
    
    Args:
        image: Input image as numpy array
        
    Returns:
        Grayscale image as numpy array
    """
    if len(image.shape) == 2:
        return image  # Already grayscale
    elif len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")

def calculate_image_quality_score(image: np.ndarray) -> float:
    """
    Calculate a quality score for an image based on various metrics
    
    Args:
        image: Input image as numpy array
        
    Returns:
        Quality score (0-100, higher is better)
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    
    # Calculate various quality metrics
    
    # 1. Sharpness (Laplacian variance)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    sharpness_score = min(laplacian_var / 100, 100)  # Normalize
    
    # 2. Contrast (standard deviation)
    contrast_score = min(gray.std() / 50, 100)  # Normalize
    
    # 3. Brightness (mean intensity)
    brightness = gray.mean()
    brightness_score = 100 - abs(brightness - 127) / 127 * 100  # Penalize extreme brightness
    
    # 4. Noise level (high frequency content)
    kernel = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])
    noise_response = cv2.filter2D(gray, cv2.CV_64F, kernel)
    noise_score = max(0, 100 - noise_response.std() / 10)  # Lower noise is better
    
    # Combine scores with weights
    quality_score = (
        sharpness_score * 0.4 +
        contrast_score * 0.3 +
        brightness_score * 0.2 +
        noise_score * 0.1
    )
    
    return min(quality_score, 100)

def create_image_grid(images: List[np.ndarray], grid_size: Optional[Tuple[int, int]] = None, 
                     padding: int = 10, background_color: int = 255) -> np.ndarray:
    """
    Create a grid of images for comparison
    
    Args:
        images: List of images as numpy arrays
        grid_size: Optional (rows, cols) tuple. If None, auto-calculated
        padding: Padding between images
        background_color: Background color (0-255)
        
    Returns:
        Grid image as numpy array
    """
    if not images:
        raise ValueError("No images provided")
    
    # Auto-calculate grid size if not provided
    if grid_size is None:
        num_images = len(images)
        cols = int(np.ceil(np.sqrt(num_images)))
        rows = int(np.ceil(num_images / cols))
        grid_size = (rows, cols)
    
    rows, cols = grid_size
    
    # Get max dimensions
    max_height = max(img.shape[0] for img in images)
    max_width = max(img.shape[1] for img in images)
    
    # Calculate grid dimensions
    grid_height = rows * max_height + (rows + 1) * padding
    grid_width = cols * max_width + (cols + 1) * padding
    
    # Create grid canvas
    if len(images[0].shape) == 2:
        # Grayscale
        grid = np.full((grid_height, grid_width), background_color, dtype=np.uint8)
    else:
        # RGB
        grid = np.full((grid_height, grid_width, 3), background_color, dtype=np.uint8)
    
    # Place images in grid
    for i, img in enumerate(images):
        if i >= rows * cols:
            break
            
        row = i // cols
        col = i % cols
        
        # Calculate position
        y_start = row * (max_height + padding) + padding
        x_start = col * (max_width + padding) + padding
        
        # Center smaller images
        img_height, img_width = img.shape[:2]
        y_center = y_start + (max_height - img_height) // 2
        x_center = x_start + (max_width - img_width) // 2
        
        # Place image
        if len(img.shape) == 2 and len(grid.shape) == 3:
            # Convert grayscale to RGB
            img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            grid[y_center:y_center + img_height, x_center:x_center + img_width] = img_rgb
        else:
            grid[y_center:y_center + img_height, x_center:x_center + img_width] = img
    
    return grid

def detect_text_regions(image: np.ndarray, min_area: int = 100) -> List[Tuple[int, int, int, int]]:
    """
    Detect text regions in an image
    
    Args:
        image: Input image as numpy array
        min_area: Minimum area for text regions
        
    Returns:
        List of bounding boxes as (x, y, w, h) tuples
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    
    # Apply morphological operations to find text regions
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    
    # Gradient
    grad_x = cv2.Sobel(gray, cv2.CV_8U, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_8U, 0, 1, ksize=3)
    gradient = cv2.addWeighted(grad_x, 0.5, grad_y, 0.5, 0)
    
    # Threshold
    _, thresh = cv2.threshold(gradient, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Morphological operations
    morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    morph = cv2.morphologyEx(morph, cv2.MORPH_OPEN, kernel)
    
    # Find contours
    contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter contours by area
    text_regions = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > min_area:
            x, y, w, h = cv2.boundingRect(contour)
            text_regions.append((x, y, w, h))
    
    return text_regions

def enhance_text_regions(image: np.ndarray, text_regions: List[Tuple[int, int, int, int]]) -> np.ndarray:
    """
    Apply targeted enhancement to text regions
    
    Args:
        image: Input image as numpy array
        text_regions: List of text regions as (x, y, w, h) tuples
        
    Returns:
        Enhanced image with text regions processed
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()
    
    enhanced = gray.copy()
    
    for x, y, w, h in text_regions:
        # Extract text region
        text_roi = gray[y:y+h, x:x+w]
        
        # Apply specific enhancements for text
        # 1. Adaptive thresholding
        adaptive = cv2.adaptiveThreshold(text_roi, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
        
        # 2. Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
        cleaned = cv2.morphologyEx(adaptive, cv2.MORPH_CLOSE, kernel)
        
        # Put back enhanced region
        enhanced[y:y+h, x:x+w] = cleaned
    
    return enhanced

def get_supported_formats() -> List[str]:
    """
    Get list of supported image formats
    
    Returns:
        List of supported file extensions
    """
    return ['jpg', 'jpeg', 'png', 'bmp', 'tiff', 'tif', 'gif', 'webp']

def is_image_file(file_path: str) -> bool:
    """
    Check if file is a supported image format
    
    Args:
        file_path: Path to file
        
    Returns:
        True if file is a supported image format
    """
    return any(file_path.lower().endswith(f'.{ext}') for ext in get_supported_formats())

def get_image_info(image: np.ndarray) -> dict:
    """
    Get information about an image
    
    Args:
        image: Input image as numpy array
        
    Returns:
        Dictionary with image information
    """
    info = {
        'shape': image.shape,
        'dtype': str(image.dtype),
        'size_bytes': image.nbytes,
        'channels': len(image.shape) if len(image.shape) == 2 else image.shape[2],
        'width': image.shape[1],
        'height': image.shape[0]
    }
    
    if len(image.shape) == 2 or image.shape[2] == 1:
        info['color_mode'] = 'grayscale'
        info['min_value'] = int(image.min())
        info['max_value'] = int(image.max())
        info['mean_value'] = float(image.mean())
    else:
        info['color_mode'] = 'rgb'
        info['min_values'] = [int(image[:,:,i].min()) for i in range(image.shape[2])]
        info['max_values'] = [int(image[:,:,i].max()) for i in range(image.shape[2])]
        info['mean_values'] = [float(image[:,:,i].mean()) for i in range(image.shape[2])]
    
    return info 