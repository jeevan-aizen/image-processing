#!/usr/bin/env python3
"""
AI Image Enhancer - Advanced image preprocessing library
Combines Real-ESRGAN AI upscaling with traditional image processing techniques
"""

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import os
import time
import logging
from typing import Optional, List, Dict, Any
from dataclasses import dataclass
from enum import Enum

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Try to import Real-ESRGAN components
try:
    import torch
    TORCH_AVAILABLE = True
    
    # Try to import Real-ESRGAN
    try:
        from basicsr.archs.rrdbnet_arch import RRDBNet
        from realesrgan import RealESRGANer
        REALESRGAN_AVAILABLE = True
        logger.info("✓ Real-ESRGAN successfully imported")
    except ImportError as e:
        logger.warning(f"Real-ESRGAN import failed: {e}")
        logger.warning("Install with: pip install basicsr facexlib gfpgan")
        REALESRGAN_AVAILABLE = False
        
except ImportError as e:
    logger.warning(f"PyTorch not available: {e}")
    TORCH_AVAILABLE = False
    REALESRGAN_AVAILABLE = False

class UpscaleMethod(Enum):
    """Available upscaling methods"""
    REALESRGAN = "realesrgan"
    LANCZOS = "lanczos"
    BICUBIC = "bicubic"
    EDSR = "edsr"

class BinarizationMethod(Enum):
    """Available binarization methods"""
    ADAPTIVE_GAUSSIAN = "adaptive_gaussian"
    ADAPTIVE_MEAN = "adaptive_mean"
    OTSU = "otsu"
    GLOBAL_THRESHOLD = "global_threshold"

class DocumentType(Enum):
    """Document types for specialized processing"""
    PHOTO = "photo"
    SCANNED_DOCUMENT = "scanned_document"
    HANDWRITTEN = "handwritten"

@dataclass
class EnhancementConfig:
    """Configuration for image enhancement"""
    upscale_method: UpscaleMethod = UpscaleMethod.REALESRGAN
    upscale_factor: int = 4
    enable_denoising: bool = True
    enable_contrast_enhancement: bool = True
    enable_gamma_correction: bool = True
    enable_binarization: bool = True
    gamma_value: float = 1.2
    clahe_clip_limit: float = 3.0
    clahe_tile_grid_size: tuple = (8, 8)
    denoise_h: int = 10
    denoise_template_window: int = 7
    denoise_search_window: int = 21
    binarization_methods: List[BinarizationMethod] = None
    realesrgan_model_path: Optional[str] = None
    realesrgan_tile_size: int = 128
    realesrgan_tile_pad: int = 10
    force_gpu: bool = True
    gpu_memory_fraction: float = 0.8
    # Scanned document specific settings
    document_type: DocumentType = DocumentType.PHOTO
    enable_background_cleaning: bool = False
    background_blur_kernel: int = 3
    background_threshold_block_size: int = 11
    background_threshold_c: int = 2
    enable_bilateral_filter: bool = False
    bilateral_d: int = 9
    bilateral_sigma_color: float = 75.0
    bilateral_sigma_space: float = 75.0
    
    def __post_init__(self):
        if self.binarization_methods is None:
            self.binarization_methods = [
                BinarizationMethod.ADAPTIVE_GAUSSIAN,
                BinarizationMethod.OTSU
            ]

class AIImageEnhancer:
    """
    Advanced AI Image Enhancer with Real-ESRGAN and traditional processing
    """
    
    def __init__(self, config: Optional[EnhancementConfig] = None):
        """
        Initialize the AI Image Enhancer
        
        Args:
            config: Enhancement configuration. If None, uses default config.
        """
        self.config = config or EnhancementConfig()
        self.realesrgan_upsampler = None
        self.torch = None
        
        # Initialize components
        self._setup_torch()
        self._setup_realesrgan()
        
        logger.info("AI Image Enhancer initialized successfully")
    
    def _setup_torch(self):
        """Setup PyTorch for GPU operations"""
        if not TORCH_AVAILABLE:
            logger.warning("PyTorch not available - GPU acceleration disabled")
            return
            
        try:
            import torch
            self.torch = torch
            
            if torch.cuda.is_available():
                gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
                logger.info(f"GPU detected: {torch.cuda.get_device_name(0)}")
                logger.info(f"GPU memory: {gpu_memory:.1f} GB")
                
                # Set memory fraction to prevent OOM
                torch.cuda.set_per_process_memory_fraction(self.config.gpu_memory_fraction)
                
            else:
                logger.warning("No GPU detected! Real-ESRGAN will not work.")
                
        except Exception as e:
            logger.error(f"PyTorch setup failed: {e}")
            self.torch = None
    
    def _setup_realesrgan(self):
        """Setup Real-ESRGAN upscaler"""
        if not REALESRGAN_AVAILABLE or self.config.upscale_method != UpscaleMethod.REALESRGAN:
            return
            
        try:
            logger.info("Loading Real-ESRGAN model...")
            
            # Use the correct model path
            model_path = '/root/jeevan/advantix/RealESRGAN_x4plus.pth'
            
            # Alternative paths to try
            alternative_paths = [
                '/root/jeevan/ai-image-enhancer/models/RealESRGAN_x4plus.pth',
                '/root/jeevan/ai-image-enhancer/RealESRGAN_x4plus.pth',
                './models/RealESRGAN_x4plus.pth',
                './RealESRGAN_x4plus.pth'
            ]
            
            # Try to find the model file
            if not os.path.exists(model_path):
                for alt_path in alternative_paths:
                    if os.path.exists(alt_path):
                        model_path = alt_path
                        break
            
            if not os.path.exists(model_path):
                logger.warning(f"Real-ESRGAN model not found at: {model_path}")
                logger.warning("Download from: https://github.com/xinntao/Real-ESRGAN/releases")
                return
            
            logger.info(f"Using Real-ESRGAN model: {model_path}")
            
            # Initialize model with correct parameters for RealESRGAN_x4plus
            model = RRDBNet(
                num_in_ch=3, 
                num_out_ch=3, 
                num_feat=64, 
                num_block=23, 
                num_grow_ch=32, 
                scale=4  # RealESRGAN_x4plus is fixed at 4x scale
            )
            
            # Initialize RealESRGANer with aggressive tiling for GPU-only processing
            self.realesrgan_upsampler = RealESRGANer(
                scale=self.config.upscale_factor,
                model_path=model_path,
                model=model,
                tile=self.config.realesrgan_tile_size,  # Smaller tiles for better GPU memory management
                tile_pad=self.config.realesrgan_tile_pad,
                pre_pad=0,
                half=self.torch.cuda.is_available() if self.torch else False,
                gpu_id=0 if self.config.force_gpu else None
            )
            
            logger.info("✓ Real-ESRGAN model loaded successfully")
            
        except Exception as e:
            logger.warning(f"Real-ESRGAN setup failed: {e}")
            self.realesrgan_upsampler = None
    
    def get_gpu_memory_info(self) -> str:
        """Get current GPU memory usage info"""
        if self.torch and self.torch.cuda.is_available():
            allocated = self.torch.cuda.memory_allocated(0) / 1024**3
            cached = self.torch.cuda.memory_reserved(0) / 1024**3
            total = self.torch.cuda.get_device_properties(0).total_memory / 1024**3
            free = total - allocated
            return f"GPU Memory: {allocated:.1f}GB used, {free:.1f}GB free, {cached:.1f}GB cached"
        return "GPU memory info not available"
    
    def _realesrgan_upscale(self, image: np.ndarray) -> np.ndarray:
        """
        AI-powered upscaling using Real-ESRGAN
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Upscaled image as numpy array
        """
        if self.realesrgan_upsampler is None:
            logger.warning("Real-ESRGAN not available, using fallback")
            return self._enhanced_basic_upscale(image)
        
        try:
            # Clear GPU cache
            if self.torch and hasattr(self.torch, 'cuda'):
                self.torch.cuda.empty_cache()
            
            # Check and resize large images for GPU memory
            height, width = image.shape[:2]
            total_pixels = height * width
            
            if total_pixels > 1200 * 1200:  # 1.44MP threshold
                logger.info(f"Large image ({width}x{height}), resizing for GPU processing")
                scale_factor = min(1200 / width, 1200 / height)
                new_width = int(width * scale_factor)
                new_height = int(height * scale_factor)
                image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
                logger.info(f"Resized to: {new_width}x{new_height}")
            
            # Convert to RGB if needed
            if len(image.shape) == 2:
                img_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            elif len(image.shape) == 3:
                img_rgb = image.copy()
            else:
                raise ValueError(f"Unsupported image shape: {image.shape}")
            
            # Convert to BGR for Real-ESRGAN
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            
            # AI upscaling
            try:
                logger.info(f"Real-ESRGAN processing: {img_bgr.shape[:2]}")
                output, _ = self.realesrgan_upsampler.enhance(img_bgr, outscale=self.config.upscale_factor)
                
                # Clear GPU cache
                if self.torch and hasattr(self.torch, 'cuda'):
                    self.torch.cuda.empty_cache()
                
            except RuntimeError as e:
                if "CUDA out of memory" in str(e):
                    logger.warning("GPU out of memory, trying smaller size")
                    # Try with smaller image
                    scale_factor = min(800 / width, 800 / height)
                    new_width = int(width * scale_factor)
                    new_height = int(height * scale_factor)
                    img_small = cv2.resize(img_bgr, (new_width, new_height), interpolation=cv2.INTER_AREA)
                    
                    if self.torch and hasattr(self.torch, 'cuda'):
                        self.torch.cuda.empty_cache()
                    
                    output, _ = self.realesrgan_upsampler.enhance(img_small, outscale=self.config.upscale_factor)
                    
                    if self.torch and hasattr(self.torch, 'cuda'):
                        self.torch.cuda.empty_cache()
                else:
                    raise e
            
            # Convert back to RGB
            output_rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
            
            # Convert back to grayscale if original was grayscale
            if len(image.shape) == 2:
                result = cv2.cvtColor(output_rgb, cv2.COLOR_RGB2GRAY)
            else:
                result = output_rgb
            
            logger.info("✓ Real-ESRGAN upscaling successful")
            return result
            
        except Exception as e:
            logger.warning(f"Real-ESRGAN upscaling failed: {e}")
            return self._enhanced_basic_upscale(image)
    
    def _enhanced_basic_upscale(self, image: np.ndarray) -> np.ndarray:
        """
        Enhanced basic upscaling using traditional methods
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Upscaled image as numpy array
        """
        try:
            # Convert to PIL for better upscaling
            if len(image.shape) == 3:
                pil_image = Image.fromarray(image)
            else:
                pil_image = Image.fromarray(image, 'L')
            
            # Calculate new size
            original_size = pil_image.size
            new_size = (original_size[0] * self.config.upscale_factor, 
                       original_size[1] * self.config.upscale_factor)
            
            # Choose resampling method
            if self.config.upscale_method == UpscaleMethod.LANCZOS:
                upscaled = pil_image.resize(new_size, Image.Resampling.LANCZOS)
            elif self.config.upscale_method == UpscaleMethod.BICUBIC:
                upscaled = pil_image.resize(new_size, Image.Resampling.BICUBIC)
            else:
                upscaled = pil_image.resize(new_size, Image.Resampling.LANCZOS)
            
            # Convert back to numpy
            upscaled_np = np.array(upscaled)
            
            # Apply unsharp masking for text clarity
            if len(upscaled_np.shape) == 2:
                # Grayscale
                blurred = cv2.GaussianBlur(upscaled_np, (0, 0), 1.5)
                sharpened = cv2.addWeighted(upscaled_np, 1.8, blurred, -0.8, 0)
            else:
                # Color - convert to grayscale first
                gray = cv2.cvtColor(upscaled_np, cv2.COLOR_RGB2GRAY)
                blurred = cv2.GaussianBlur(gray, (0, 0), 1.5)
                sharpened = cv2.addWeighted(gray, 1.8, blurred, -0.8, 0)
            
            # Apply edge enhancement
            kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
            edge_enhanced = cv2.filter2D(sharpened, -1, kernel)
            
            # Ensure values are in valid range
            result = np.clip(edge_enhanced, 0, 255).astype(np.uint8)
            
            logger.info("✓ Enhanced basic upscaling completed")
            return result
            
        except Exception as e:
            logger.error(f"Enhanced basic upscaling failed: {e}")
            # Fallback to simple upscaling
            height, width = image.shape[:2]
            interpolation = cv2.INTER_CUBIC if self.config.upscale_method == UpscaleMethod.BICUBIC else cv2.INTER_LANCZOS4
            return cv2.resize(image, (width * self.config.upscale_factor, height * self.config.upscale_factor), interpolation=interpolation)
    
    def _denoise_image(self, image: np.ndarray) -> np.ndarray:
        """
        Apply denoising to the image
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Denoised image as numpy array
        """
        if not self.config.enable_denoising:
            return image
            
        try:
            return cv2.fastNlMeansDenoising(
                image, 
                h=self.config.denoise_h,
                templateWindowSize=self.config.denoise_template_window,
                searchWindowSize=self.config.denoise_search_window
            )
        except Exception as e:
            logger.warning(f"Denoising failed: {e}")
            return image
    
    def _enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """
        Enhance contrast using CLAHE
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Contrast enhanced image as numpy array
        """
        if not self.config.enable_contrast_enhancement:
            return image
            
        try:
            clahe = cv2.createCLAHE(
                clipLimit=self.config.clahe_clip_limit,
                tileGridSize=self.config.clahe_tile_grid_size
            )
            return clahe.apply(image)
        except Exception as e:
            logger.warning(f"Contrast enhancement failed: {e}")
            return image
    
    def _apply_gamma_correction(self, image: np.ndarray) -> np.ndarray:
        """
        Apply gamma correction
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Gamma corrected image as numpy array
        """
        if not self.config.enable_gamma_correction:
            return image
            
        try:
            gamma_corrected = np.power(image / 255.0, self.config.gamma_value) * 255.0
            return gamma_corrected.astype(np.uint8)
        except Exception as e:
            logger.warning(f"Gamma correction failed: {e}")
            return image
    
    def _clean_scanned_document_background(self, image: np.ndarray) -> np.ndarray:
        """
        Clean background specifically for scanned documents
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Background-cleaned image
        """
        if not self.config.enable_background_cleaning or self.config.document_type != DocumentType.SCANNED_DOCUMENT:
            return image
            
        logger.info("Cleaning scanned document background...")
        
        try:
            # Step 1: Pre-processing to reduce noise
            # Apply bilateral filter if enabled (reduces noise while preserving edges)
            if self.config.enable_bilateral_filter:
                filtered = cv2.bilateralFilter(
                    image, 
                    self.config.bilateral_d, 
                    self.config.bilateral_sigma_color,
                    self.config.bilateral_sigma_space
                )
            else:
                filtered = image.copy()
            
            # Step 2: Enhanced background detection using multiple methods
            # Method 1: Simple Otsu threshold for initial separation
            _, otsu_mask = cv2.threshold(filtered, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # Method 2: Adaptive threshold with larger block size for better background detection
            adaptive_mask = cv2.adaptiveThreshold(
                filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
                max(21, self.config.background_threshold_block_size), 
                self.config.background_threshold_c
            )
            
            # Method 3: Morphological operations to clean up the mask
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            # Clean up small noise in the mask
            otsu_cleaned = cv2.morphologyEx(otsu_mask, cv2.MORPH_CLOSE, kernel)
            otsu_cleaned = cv2.morphologyEx(otsu_cleaned, cv2.MORPH_OPEN, kernel)
            
            # Step 3: Ultra-conservative approach for high-quality documents
            # Only clean areas where we're very confident it's background
            
            # Create an intersection mask - only where both methods strongly agree it's background
            intersection_mask = cv2.bitwise_and(otsu_cleaned, adaptive_mask)
            
            # Additional safety: erode the mask to be even more conservative
            erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            safe_background_mask = cv2.erode(intersection_mask, erode_kernel, iterations=1)
            
            # Step 4: Gentle background cleaning
            result = image.copy()
            
            # Only apply background cleaning to very confident background areas
            # Use a blend instead of hard replacement for smoother results
            background_pixels = safe_background_mask == 255
            if np.any(background_pixels):
                # Gentle brightening instead of hard white replacement
                result[background_pixels] = np.minimum(255, result[background_pixels] * 1.1 + 20).astype(np.uint8)
            
            # Step 5: Minimal cleanup only if needed
            # Only apply median filter if there are obvious noise pixels
            noise_threshold = 0.1  # Only if more than 10% of pixels might be noise
            if self.config.background_threshold_block_size < 20:  # Only for smaller block sizes
                result = cv2.medianBlur(result, 3)
            
            # Step 6: Skip sharpening for minimal processing mode
            # Only sharpen if upscaling or other processing was applied
            if self.config.upscale_factor > 1:
                # Very mild sharpening
                sharpening_kernel = np.array([[0,-0.5,0], [-0.5,3,-0.5], [0,-0.5,0]])
                result = cv2.filter2D(result, -1, sharpening_kernel)
            
            # Ensure values are in valid range
            result = np.clip(result, 0, 255).astype(np.uint8)
            
            return result
            
        except Exception as e:
            logger.warning(f"Background cleaning failed: {e}")
            return image

    def _intelligent_scanned_document_enhancement(self, image: np.ndarray) -> np.ndarray:
        """
        Intelligent enhancement specifically designed for scanned documents
        
        This method combines multiple advanced techniques to:
        1. Reduce noise while preserving text quality
        2. Enhance text clarity and readability
        3. Clean backgrounds intelligently
        4. Optimize for OCR performance
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Intelligently enhanced image optimized for scanned documents
        """
        logger.info("Applying intelligent scanned document enhancement...")
        
        try:
            # Step 1: Advanced noise reduction with edge preservation
            enhanced = self._advanced_noise_reduction(image)
            
            # Step 2: Text-aware background cleaning
            enhanced = self._text_aware_background_cleaning(enhanced)
            
            # Step 3: Selective text enhancement
            enhanced = self._selective_text_enhancement(enhanced)
            
            # Step 4: Adaptive contrast and brightness optimization
            enhanced = self._adaptive_contrast_optimization(enhanced)
            
            # Step 5: Final cleanup and sharpening
            enhanced = self._final_scanned_document_cleanup(enhanced)
            
            return enhanced
            
        except Exception as e:
            logger.warning(f"Intelligent scanned document enhancement failed: {e}")
            return image

    def _advanced_noise_reduction(self, image: np.ndarray) -> np.ndarray:
        """
        Advanced noise reduction using multiple techniques
        """
        try:
            # Multi-stage noise reduction
            result = image.copy()
            
            # Stage 1: Bilateral filter (reduces noise while preserving edges)
            result = cv2.bilateralFilter(result, 9, 75, 75)
            
            # Stage 2: Non-local means denoising for more aggressive noise reduction
            result = cv2.fastNlMeansDenoising(result, None, 10, 7, 21)
            
            # Stage 3: Morphological noise reduction
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, kernel)
            result = cv2.morphologyEx(result, cv2.MORPH_OPEN, kernel)
            
            return result
            
        except Exception as e:
            logger.warning(f"Advanced noise reduction failed: {e}")
            return image

    def _text_aware_background_cleaning(self, image: np.ndarray) -> np.ndarray:
        """
        Clean background while preserving text quality using gradient-based text detection
        """
        try:
            # Detect text regions using gradient analysis
            text_mask = self._detect_text_regions(image)
            
            # Create background mask (inverse of text mask)
            background_mask = cv2.bitwise_not(text_mask)
            
            # Apply strong cleaning to background areas
            cleaned_background = self._clean_background_regions(image, background_mask)
            
            # Preserve original text areas
            result = image.copy()
            result[background_mask == 255] = cleaned_background[background_mask == 255]
            
            return result
            
        except Exception as e:
            logger.warning(f"Text-aware background cleaning failed: {e}")
            return image

    def _detect_text_regions(self, image: np.ndarray) -> np.ndarray:
        """
        🔤 IMPROVED: Balanced text detection for poor quality documents
        """
        try:
            # Simple but effective dual-method text detection
            
            # Method 1: Enhanced gradient-based detection (sensitive to faint text)
            grad_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
            grad_magnitude = np.sqrt(grad_x**2 + grad_y**2)
            grad_magnitude = np.uint8(grad_magnitude)
            
            # More sensitive threshold for faint text
            threshold_value = cv2.threshold(grad_magnitude, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
            _, grad_mask = cv2.threshold(grad_magnitude, max(8, threshold_value * 0.7), 255, cv2.THRESH_BINARY)
            
            # Method 2: Adaptive threshold for local text detection
            adaptive_mask = cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
            # Invert to get text regions (dark text on light background)
            adaptive_mask = cv2.bitwise_not(adaptive_mask)
            
            # Combine both methods
            combined_mask = cv2.bitwise_or(grad_mask, adaptive_mask)
            
            # Gentle morphological operations to connect text
            kernel_small = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel_small, iterations=1)
            
            # Light dilation to ensure we capture text areas
            kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4, 4))
            combined_mask = cv2.dilate(combined_mask, kernel_dilate, iterations=1)
            
            # Remove very small noise (but keep small text components)
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(combined_mask, connectivity=8)
            min_area = 25  # Smaller minimum area to preserve small text
            filtered_mask = np.zeros_like(combined_mask)
            for i in range(1, num_labels):  # Skip background (label 0)
                if stats[i, cv2.CC_STAT_AREA] >= min_area:
                    filtered_mask[labels == i] = 255
            
            return filtered_mask
            
        except Exception as e:
            logger.warning(f"Text region detection failed: {e}")
            # Simple fallback
            grad_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
            grad_magnitude = np.sqrt(grad_x**2 + grad_y**2)
            grad_magnitude = np.uint8(grad_magnitude)
            _, text_mask = cv2.threshold(grad_magnitude, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            return text_mask

    def _clean_background_regions(self, image: np.ndarray, background_mask: np.ndarray) -> np.ndarray:
        """
        Aggressively clean background regions
        """
        try:
            result = image.copy()
            
            # Apply Gaussian blur to background areas
            blurred = cv2.GaussianBlur(image, (5, 5), 0)
            
            # Apply adaptive thresholding for better background separation
            adaptive_thresh = cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
            
            # Brighten background areas
            background_pixels = background_mask == 255
            result[background_pixels] = np.minimum(255, result[background_pixels] * 1.3 + 40).astype(np.uint8)
            
            # Apply additional cleaning to very dark background noise
            noise_threshold = 180
            noise_pixels = (background_mask == 255) & (result < noise_threshold)
            result[noise_pixels] = 255
            
            return result
            
        except Exception as e:
            logger.warning(f"Background cleaning failed: {e}")
            return image

    def _selective_text_enhancement(self, image: np.ndarray) -> np.ndarray:
        """
        Enhance text areas specifically while preserving font edges
        """
        try:
            # Detect text regions again for enhancement
            text_mask = self._detect_text_regions(image)
            
            # **IMPROVEMENT 1: Less aggressive sharpening kernel**
            # Gentler sharpening that preserves font edges
            sharpening_kernel = np.array([
                [0, -1, 0],
                [-1, 5, -1],
                [0, -1, 0]
            ])
            sharpened = cv2.filter2D(image, -1, sharpening_kernel)
            
            # **IMPROVEMENT 2: More conservative unsharp masking**
            # Reduce the strength to preserve font edges
            gaussian = cv2.GaussianBlur(image, (3, 3), 0)
            unsharp = cv2.addWeighted(image, 1.2, gaussian, -0.2, 0)  # Less aggressive
            
            # **IMPROVEMENT 3: Bilateral filter for edge-preserving smoothing**
            # Apply bilateral filter to reduce noise while preserving edges
            bilateral = cv2.bilateralFilter(image, 9, 75, 75)
            
            # **IMPROVEMENT 4: Smart blending based on text confidence**
            # Blend different enhancements based on text region confidence
            result = image.copy()
            text_pixels = text_mask == 255
            
            # Apply gentle enhancement to text areas
            # Use bilateral filter result with slight unsharp masking
            enhanced_text = cv2.addWeighted(bilateral, 0.7, unsharp, 0.3, 0)
            result[text_pixels] = enhanced_text[text_pixels]
            
            # **IMPROVEMENT 5: Edge preservation check**
            # Ensure we haven't lost important edge information
            original_edges = cv2.Canny(image, 50, 150)
            enhanced_edges = cv2.Canny(result, 50, 150)
            
            # If we've lost too many edges, blend back with original
            original_edge_count = np.sum(original_edges > 0)
            enhanced_edge_count = np.sum(enhanced_edges > 0)
            
            if enhanced_edge_count < original_edge_count * 0.8:  # Lost more than 20% of edges
                # Blend back with original to preserve edges
                result = cv2.addWeighted(result, 0.7, image, 0.3, 0)
            
            return result
            
        except Exception as e:
            logger.warning(f"Selective text enhancement failed: {e}")
            return image

    def _adaptive_contrast_optimization(self, image: np.ndarray) -> np.ndarray:
        """
        Optimize contrast adaptively for scanned documents using improved CLAHE
        """
        try:
            # Analyze image statistics for adaptive parameters
            mean_brightness = np.mean(image)
            contrast_level = np.std(image)
            height, width = image.shape[:2]
            
            # **IMPROVEMENT 1: Better adaptive clip limits to prevent overexposure**
            # More conservative clip limits based on image characteristics
            if contrast_level < 30:  # Very low contrast
                clip_limit = 2.5
            elif contrast_level < 50:  # Low contrast
                clip_limit = 2.0
            elif contrast_level < 80:  # Medium contrast
                clip_limit = 1.5
            else:  # High contrast - be very conservative
                clip_limit = 1.0
            
            # **IMPROVEMENT 2: Adaptive tile size based on image resolution**
            # Larger tiles for larger images, smaller for smaller images
            if width > 2000 or height > 2000:
                tile_size = (16, 16)  # Larger tiles for high-res images
            elif width > 1000 or height > 1000:
                tile_size = (8, 8)   # Standard tiles for medium-res images
            else:
                tile_size = (4, 4)   # Smaller tiles for low-res images
            
            # **IMPROVEMENT 3: Pure CLAHE without histogram equalization**
            # Remove histogram equalization blending that causes overexposure
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
            enhanced = clahe.apply(image)
            
            # **IMPROVEMENT 4: Conservative blending with original**
            # Blend with original image to prevent over-enhancement
            alpha = 0.8  # More weight to CLAHE result
            beta = 0.2   # Less weight to original
            result = cv2.addWeighted(enhanced, alpha, image, beta, 0)
            
            # **IMPROVEMENT 5: Gentle brightness adjustment if needed**
            # Only adjust brightness if image is too dark or too bright
            if mean_brightness < 80:  # Too dark
                result = cv2.convertScaleAbs(result, alpha=1.0, beta=10)
            elif mean_brightness > 200:  # Too bright
                result = cv2.convertScaleAbs(result, alpha=1.0, beta=-10)
            
            return result
            
        except Exception as e:
            logger.warning(f"Adaptive contrast optimization failed: {e}")
            return image

    def _final_scanned_document_cleanup(self, image: np.ndarray) -> np.ndarray:
        """
        Final cleanup and optimization for scanned documents
        """
        try:
            # Apply median filter for final noise reduction
            result = cv2.medianBlur(image, 3)
            
            # Apply mild sharpening for text clarity
            sharpening_kernel = np.array([
                [0, -1, 0],
                [-1, 5, -1],
                [0, -1, 0]
            ])
            result = cv2.filter2D(result, -1, sharpening_kernel)
            
            # Final brightness and contrast adjustment
            result = cv2.convertScaleAbs(result, alpha=1.1, beta=5)
            
            # Ensure values are in valid range
            result = np.clip(result, 0, 255).astype(np.uint8)
            
            return result
            
        except Exception as e:
            logger.warning(f"Final cleanup failed: {e}")
            return image

    def _binarize_image(self, image: np.ndarray) -> List[np.ndarray]:
        """
        Apply various binarization techniques with improved parameters to preserve font edges
        
        Args:
            image: Input image as numpy array
            
        Returns:
            List of binarized images
        """
        if not self.config.enable_binarization:
            return [image]
            
        results = []
        
        # **IMPROVEMENT: Adaptive parameters based on image characteristics**
        height, width = image.shape[:2]
        mean_brightness = np.mean(image)
        contrast_level = np.std(image)
        
        # **IMPROVEMENT 1: Better block size calculation**
        # Larger block sizes preserve more context and font edges
        if width > 2000 or height > 2000:
            block_size = 31  # Large block for high-res images
        elif width > 1000 or height > 1000:
            block_size = 21  # Medium block for medium-res images
        else:
            block_size = 15  # Smaller block for low-res images
        
        # Ensure block size is odd
        if block_size % 2 == 0:
            block_size += 1
            
        # **IMPROVEMENT 2: More conservative C values**
        # Higher C values are less aggressive, preserve more font edges
        if contrast_level < 30:  # Low contrast - be more conservative
            c_value = 8
        elif contrast_level < 50:  # Medium contrast
            c_value = 6
        else:  # High contrast - can be slightly more aggressive
            c_value = 4
        
        for method in self.config.binarization_methods:
            try:
                if method == BinarizationMethod.ADAPTIVE_GAUSSIAN:
                    # **IMPROVEMENT 3: Use calculated adaptive parameters**
                    binary = cv2.adaptiveThreshold(
                        image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 
                        block_size, c_value
                    )
                elif method == BinarizationMethod.ADAPTIVE_MEAN:
                    # **IMPROVEMENT 4: Use calculated adaptive parameters**
                    binary = cv2.adaptiveThreshold(
                        image, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 
                        block_size, c_value
                    )
                elif method == BinarizationMethod.OTSU:
                    # **IMPROVEMENT 5: Add Gaussian blur before Otsu for better results**
                    blurred = cv2.GaussianBlur(image, (3, 3), 0)
                    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                elif method == BinarizationMethod.GLOBAL_THRESHOLD:
                    # **IMPROVEMENT 6: Use adaptive threshold based on image brightness**
                    threshold_value = int(mean_brightness * 0.8)  # More conservative threshold
                    threshold_value = max(100, min(180, threshold_value))  # Clamp to reasonable range
                    _, binary = cv2.threshold(image, threshold_value, 255, cv2.THRESH_BINARY)
                else:
                    continue
                    
                results.append(binary)
                
            except Exception as e:
                logger.warning(f"Binarization method {method} failed: {e}")
                continue
        
        return results if results else [image]
    
    def _apply_morphological_cleanup(self, images: List[np.ndarray]) -> List[np.ndarray]:
        """
        Apply morphological operations for cleanup and text thickening
        
        Args:
            images: List of input images
            
        Returns:
            List of cleaned images
        """
        cleaned_images = []
        
        # Use different kernels based on gamma value (text boldness indicator)
        if hasattr(self.config, 'gamma_value') and self.config.gamma_value >= 1.3:
            # 🔤 GENTLE TEXT BOLDNESS MODE - Controlled text thickening
            
            # Conservative kernels for gentle text thickening
            kernel_small = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
            kernel_medium = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            
            for img in images:
                try:
                    # 💡 GENTLE TEXT THICKENING PIPELINE (that actually works)
                    
                    # 1. Light noise removal
                    opened = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel_small)
                    
                    # 2. Gentle text thickening
                    dilated = cv2.dilate(opened, kernel_medium, iterations=1)
                    
                    # 3. Fill small gaps in text
                    closed = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, kernel_small)
                    
                    # 4. Final gentle dilation for text boldness
                    final_result = cv2.dilate(closed, kernel_medium, iterations=1)
                    
                    cleaned_images.append(final_result)
                    
                except Exception as e:
                    logger.warning(f"Gentle text thickening failed: {e}")
                    cleaned_images.append(img)
        else:
            # Standard cleanup mode
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
            
            for img in images:
                try:
                    # Standard noise removal and gap filling
                    opened = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
                    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
                    cleaned_images.append(closed)
                except Exception as e:
                    logger.warning(f"Morphological cleanup failed: {e}")
                    cleaned_images.append(img)
        
        return cleaned_images
    
    def enhance_image(self, image: np.ndarray, return_all_variants: bool = False) -> np.ndarray | List[np.ndarray]:
        """
        Main image enhancement function
        
        Args:
            image: Input image as numpy array (RGB or grayscale)
            return_all_variants: If True, returns all binarized variants. If False, returns best result.
            
        Returns:
            Enhanced image(s) as numpy array(s)
        """
        logger.info("Starting image enhancement...")
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        # Use intelligent scanned document enhancement for scanned documents
        if self.config.document_type == DocumentType.SCANNED_DOCUMENT:
            logger.info("Using intelligent scanned document enhancement pipeline...")
            
            # Apply AI upscaling first if enabled
            if self.config.upscale_factor > 1:
                logger.info("Step 1: AI Upscaling...")
                if self.config.upscale_method == UpscaleMethod.REALESRGAN:
                    upscaled = self._realesrgan_upscale(gray)
                else:
                    upscaled = self._enhanced_basic_upscale(gray)
            else:
                upscaled = gray
            
            # Apply intelligent scanned document enhancement
            logger.info("Step 2: Intelligent Scanned Document Enhancement...")
            enhanced = self._intelligent_scanned_document_enhancement(upscaled)
            
            # Apply binarization if enabled
            if self.config.enable_binarization:
                logger.info("Step 3: Binarization...")
                binarized_images = self._binarize_image(enhanced)
                
                # Apply morphological cleanup
                logger.info("Step 4: Morphological Cleanup...")
                cleaned_images = self._apply_morphological_cleanup(binarized_images)
                
                logger.info(f"Enhancement complete! Generated {len(cleaned_images)} variants.")
                
                if return_all_variants:
                    return cleaned_images
                else:
                    return cleaned_images[0] if cleaned_images else enhanced
            else:
                logger.info("Enhancement complete! Skipping binarization as requested.")
                return enhanced
                
        else:
            # Standard enhancement pipeline for photos and other documents
            logger.info("Using standard enhancement pipeline...")
            
            # Step 1: AI Upscaling
            logger.info("Step 1: AI Upscaling...")
            if self.config.upscale_method == UpscaleMethod.REALESRGAN:
                upscaled = self._realesrgan_upscale(gray)
            else:
                upscaled = self._enhanced_basic_upscale(gray)
            
            # Step 2: Denoising
            logger.info("Step 2: Denoising...")
            denoised = self._denoise_image(upscaled)
            
            # Step 3: Contrast Enhancement
            logger.info("Step 3: Contrast Enhancement...")
            contrast_enhanced = self._enhance_contrast(denoised)
            
            # Step 4: Gamma Correction
            logger.info("Step 4: Gamma Correction...")
            gamma_corrected = self._apply_gamma_correction(contrast_enhanced)
            
            # Step 4.5: Background Cleaning for Scanned Documents
            background_cleaned = self._clean_scanned_document_background(gamma_corrected)
            
            # Step 5: Binarization
            logger.info("Step 5: Binarization...")
            binarized_images = self._binarize_image(background_cleaned)
            
            # Step 6: Morphological Cleanup
            logger.info("Step 6: Morphological Cleanup...")
            cleaned_images = self._apply_morphological_cleanup(binarized_images)
            
            logger.info(f"Enhancement complete! Generated {len(cleaned_images)} variants.")
            
            if return_all_variants:
                return cleaned_images
            else:
                # Return the first (usually best) variant
                return cleaned_images[0] if cleaned_images else background_cleaned
    
    def enhance_image_from_path(self, image_path: str, return_all_variants: bool = False) -> np.ndarray | List[np.ndarray]:
        """
        Enhance image from file path (supports images and PDFs)
        
        Args:
            image_path: Path to input image file or PDF
            return_all_variants: If True, returns all binarized variants
            
        Returns:
            Enhanced image(s) as numpy array(s)
        """
        try:
            # Import load_image from utils (supports PDF)
            from ..utils.image_utils import load_image
            
            # Load image (handles PDF conversion automatically)
            image_rgb = load_image(image_path)
            
            return self.enhance_image(image_rgb, return_all_variants)
            
        except Exception as e:
            logger.error(f"Error enhancing image from path: {e}")
            raise
    
    def save_enhanced_image(self, enhanced_image: np.ndarray, output_path: str):
        """
        Save enhanced image to file
        
        Args:
            enhanced_image: Enhanced image as numpy array
            output_path: Path to save the image
        """
        try:
            # Convert to PIL and save
            if len(enhanced_image.shape) == 2:
                pil_image = Image.fromarray(enhanced_image, 'L')
            else:
                pil_image = Image.fromarray(enhanced_image)
            
            pil_image.save(output_path)
            logger.info(f"Enhanced image saved to: {output_path}")
            
        except Exception as e:
            logger.error(f"Error saving enhanced image: {e}")
            raise
    
    def batch_enhance(self, input_dir: str, output_dir: str, file_extensions: List[str] = None) -> Dict[str, bool]:
        """
        Batch enhance all images in a directory (supports images and PDFs)
        
        Args:
            input_dir: Directory containing input images and PDFs
            output_dir: Directory to save enhanced images
            file_extensions: List of file extensions to process (default: ['jpg', 'jpeg', 'png', 'bmp', 'pdf'])
            
        Returns:
            Dictionary mapping file names to success status
        """
        if file_extensions is None:
            file_extensions = ['jpg', 'jpeg', 'png', 'bmp', 'tiff', 'tif', 'pdf']
        
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        results = {}
        
        # Process all images in directory
        for filename in os.listdir(input_dir):
            if any(filename.lower().endswith(ext) for ext in file_extensions):
                input_path = os.path.join(input_dir, filename)
                output_path = os.path.join(output_dir, f"enhanced_{filename}")
                
                try:
                    logger.info(f"Processing: {filename}")
                    enhanced = self.enhance_image_from_path(input_path)
                    self.save_enhanced_image(enhanced, output_path)
                    results[filename] = True
                    
                except Exception as e:
                    logger.error(f"Failed to process {filename}: {e}")
                    results[filename] = False
        
        logger.info(f"Batch processing complete. Processed {len(results)} files.")
        return results
    
    def assess_image_quality(self, image_path: str) -> Dict[str, Any]:
        """
        Assess image quality to determine if enhancement is needed
        
        Args:
            image_path: Path to input image
            
        Returns:
            Dictionary with quality assessment and recommendations
        """
        try:
            from ..utils.image_utils import load_image, calculate_image_quality_score
            
            # Load and analyze image
            image = load_image(image_path)
            quality_score = calculate_image_quality_score(image)
            
            # Analyze image characteristics
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                gray = image.copy()
            
            # Check sharpness (Laplacian variance)
            sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
            
            # Check contrast (standard deviation)
            contrast = gray.std()
            
            # Check noise level (difference between original and blurred)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            noise_level = np.mean(np.abs(gray.astype(float) - blurred.astype(float)))
            
            # Check if background is already clean (count of near-white pixels)
            white_threshold = 240
            background_cleanliness = np.sum(gray > white_threshold) / gray.size
            
            # Determine recommendation
            is_high_quality = (
                quality_score > 15 and  # Good overall quality
                sharpness > 100 and     # Sharp text
                contrast > 30 and       # Good contrast
                noise_level < 5 and     # Low noise
                background_cleanliness > 0.3  # Clean background
            )
            
            if is_high_quality:
                recommendation = "USE_ORIGINAL"
                reason = "Image is already excellent quality - no enhancement needed"
            elif quality_score > 10:
                recommendation = "MINIMAL_ENHANCEMENT"
                reason = "Good quality - use minimal enhancement only"
            else:
                recommendation = "FULL_ENHANCEMENT"
                reason = "Poor quality - full enhancement recommended"
            
            return {
                'quality_score': quality_score,
                'sharpness': sharpness,
                'contrast': contrast,
                'noise_level': noise_level,
                'background_cleanliness': background_cleanliness,
                'recommendation': recommendation,
                'reason': reason,
                'is_high_quality': is_high_quality
            }
            
        except Exception as e:
            logger.error(f"Quality assessment failed: {e}")
            return {
                'recommendation': 'UNKNOWN',
                'reason': f'Assessment failed: {e}',
                'is_high_quality': False
            }

    def smart_enhance(self, image_path: str, output_path: str = None) -> Dict[str, Any]:
        """
        Smart enhancement that assesses quality first and chooses best approach
        
        Args:
            image_path: Path to input image
            output_path: Path to save result (optional)
            
        Returns:
            Dictionary with results and recommendation
        """
        # Assess image quality first
        assessment = self.assess_image_quality(image_path)
        
        result = {
            'assessment': assessment,
            'action_taken': None,
            'output_path': None,
            'processing_time': 0
        }
        
        if assessment['recommendation'] == 'USE_ORIGINAL':
            # Just copy the original - no processing needed
            if output_path:
                import shutil
                shutil.copy2(image_path, output_path)
                result['output_path'] = output_path
            result['action_taken'] = 'ORIGINAL_COPIED'
            logger.info("✅ Original image is excellent quality - no enhancement applied")
            
        elif assessment['recommendation'] == 'MINIMAL_ENHANCEMENT':
            # Use minimal preset
            start_time = time.time()
            config = PresetConfigs.scanned_document_minimal()
            enhancer = AIImageEnhancer(config)
            enhanced = enhancer.enhance_image_from_path(image_path)
            if output_path:
                enhancer.save_enhanced_image(enhanced, output_path)
                result['output_path'] = output_path
            result['processing_time'] = time.time() - start_time
            result['action_taken'] = 'MINIMAL_ENHANCEMENT'
            logger.info("🔧 Applied minimal enhancement")
            
        else:
            # Use recommended enhancement
            start_time = time.time()
            enhanced = self.enhance_image_from_path(image_path)
            if output_path:
                self.save_enhanced_image(enhanced, output_path)
                result['output_path'] = output_path
            result['processing_time'] = time.time() - start_time
            result['action_taken'] = 'FULL_ENHANCEMENT'
            logger.info("🚀 Applied full enhancement")
        
        return result

# Preset configurations for common use cases
class PresetConfigs:
    """Preset configurations for different document types"""
    
    @staticmethod
    def scanned_document_clean() -> EnhancementConfig:
        """
        Clean preset for scanned documents - minimal processing with background cleaning
        Best for: Invoices, receipts, simple documents
        """
        return EnhancementConfig(
            document_type=DocumentType.SCANNED_DOCUMENT,
            upscale_method=UpscaleMethod.LANCZOS,
            upscale_factor=2,
            enable_denoising=False,  # Disable denoising to avoid introducing noise
            enable_contrast_enhancement=True,
            clahe_clip_limit=1.5,  # Very gentle contrast
            enable_gamma_correction=True,
            gamma_value=1.05,  # Minimal gamma adjustment
            enable_background_cleaning=True,
            background_threshold_block_size=21,  # Larger block size for better background detection
            background_threshold_c=3,
            enable_bilateral_filter=False,
            enable_binarization=True,
            binarization_methods=[BinarizationMethod.ADAPTIVE_GAUSSIAN],
        )
    
    @staticmethod
    def scanned_document_text_focus() -> EnhancementConfig:
        """
        Text-focused preset for scanned documents - enhanced text clarity
        Best for: Text-heavy documents, forms, contracts
        """
        return EnhancementConfig(
            document_type=DocumentType.SCANNED_DOCUMENT,
            upscale_method=UpscaleMethod.LANCZOS,
            upscale_factor=2,  # Reduced upscale factor
            enable_denoising=False,  # Disable denoising to avoid noise
            enable_contrast_enhancement=True,
            clahe_clip_limit=2.0,  # Reduced contrast enhancement
            enable_gamma_correction=True,
            gamma_value=1.1,  # Reduced gamma
            enable_background_cleaning=True,
            background_threshold_block_size=25,  # Larger block size
            background_threshold_c=4,
            enable_bilateral_filter=True,
            bilateral_d=5,  # Reduced bilateral filter strength
            bilateral_sigma_color=50.0,
            bilateral_sigma_space=50.0,
            enable_binarization=True,
            binarization_methods=[BinarizationMethod.ADAPTIVE_MEAN],
        )
    
    @staticmethod
    def scanned_document_minimal() -> EnhancementConfig:
        """
        Minimal processing for high-quality scanned documents
        Best for: Already good quality scans that just need light touch-up
        """
        return EnhancementConfig(
            document_type=DocumentType.SCANNED_DOCUMENT,
            upscale_method=UpscaleMethod.LANCZOS,
            upscale_factor=1,  # No upscaling to avoid introducing artifacts
            enable_denoising=False,  # No denoising
            enable_contrast_enhancement=False,  # No contrast enhancement
            enable_gamma_correction=False,  # No gamma correction
            enable_background_cleaning=True,  # Only background cleaning
            background_threshold_block_size=51,  # Very large block size for gentle cleaning
            background_threshold_c=8,  # Conservative threshold
            enable_bilateral_filter=False,  # No filtering
            enable_binarization=False,  # No binarization to preserve original quality
        )
    
    @staticmethod
    def scanned_document_ocr_optimized() -> EnhancementConfig:
        """
        OCR-optimized preset for scanned documents - minimal processing for best OCR results
        Best for: Documents that need OCR processing
        """
        return EnhancementConfig(
            document_type=DocumentType.SCANNED_DOCUMENT,
            upscale_method=UpscaleMethod.LANCZOS,
            upscale_factor=2,
            enable_denoising=False,  # No denoising - can introduce artifacts
            enable_contrast_enhancement=True,
            clahe_clip_limit=1.2,  # Minimal contrast enhancement
            enable_gamma_correction=False,  # No gamma correction
            enable_background_cleaning=True,
            background_threshold_block_size=31,  # Large block size for stable background detection
            background_threshold_c=5,
            enable_bilateral_filter=False,  # No bilateral filter
            enable_binarization=True,
            binarization_methods=[BinarizationMethod.ADAPTIVE_GAUSSIAN],  # Best for OCR
        )
    
    @staticmethod
    def scanned_document_aggressive() -> EnhancementConfig:
        """
        Aggressive preset for poor quality scanned documents
        Best for: Low-quality scans, old documents, faded text
        """
        return EnhancementConfig(
            document_type=DocumentType.SCANNED_DOCUMENT,
            upscale_method=UpscaleMethod.LANCZOS,
            upscale_factor=4,
            enable_denoising=True,
            denoise_h=15,  # Strong denoising
            enable_contrast_enhancement=True,
            clahe_clip_limit=4.0,  # Strong contrast
            enable_gamma_correction=True,
            gamma_value=1.4,  # Strong gamma
            enable_background_cleaning=True,
            background_blur_kernel=5,
            background_threshold_block_size=13,
            background_threshold_c=4,
            enable_bilateral_filter=True,
            bilateral_d=9,
            bilateral_sigma_color=100.0,
            bilateral_sigma_space=100.0,
            enable_binarization=True,
            binarization_methods=[
                BinarizationMethod.ADAPTIVE_GAUSSIAN,
                BinarizationMethod.ADAPTIVE_MEAN,
                BinarizationMethod.OTSU
            ],
        )
    
    @staticmethod
    def photo_standard() -> EnhancementConfig:
        """
        Standard preset for photo enhancement (original behavior)
        Best for: Regular photos, general image enhancement
        """
        return EnhancementConfig(
            document_type=DocumentType.PHOTO,
            upscale_method=UpscaleMethod.REALESRGAN,
            upscale_factor=4,
            enable_denoising=True,
            denoise_h=10,
            enable_contrast_enhancement=True,
            clahe_clip_limit=3.0,
            enable_gamma_correction=True,
            gamma_value=1.2,
            enable_background_cleaning=False,  # No background cleaning for photos
            enable_binarization=True,
            binarization_methods=[
                BinarizationMethod.ADAPTIVE_GAUSSIAN,
                BinarizationMethod.OTSU
            ],
        ) 

    @staticmethod
    def scanned_document_intelligent() -> EnhancementConfig:
        """
        Intelligent preset for scanned documents with advanced noise reduction and text enhancement
        Best for: Documents with noise and text quality issues
        Output: Single enhanced grayscale image optimized for readability and OCR
        """
        return EnhancementConfig(
            document_type=DocumentType.SCANNED_DOCUMENT,
            upscale_method=UpscaleMethod.REALESRGAN,
            upscale_factor=1,  # Skip upscaling for faster processing
            enable_denoising=True,
            denoise_h=8,
            enable_contrast_enhancement=True,
            clahe_clip_limit=3.0,
            enable_gamma_correction=False,
            gamma_value=1.0,
            enable_background_cleaning=True,
            background_threshold_block_size=11,
            background_threshold_c=2,
            enable_bilateral_filter=True,
            bilateral_d=9,
            bilateral_sigma_color=75.0,
            bilateral_sigma_space=75.0,
            enable_binarization=False,  # Output single enhanced grayscale image
            binarization_methods=[BinarizationMethod.ADAPTIVE_GAUSSIAN],
        )

    @staticmethod
    def scanned_document_noise_reduction() -> EnhancementConfig:
        """
        Noise reduction focused preset for scanned documents
        Best for: Documents with significant noise issues
        Output: Single enhanced grayscale image with aggressive noise reduction
        """
        return EnhancementConfig(
            document_type=DocumentType.SCANNED_DOCUMENT,
            upscale_method=UpscaleMethod.REALESRGAN,
            upscale_factor=1,
            enable_denoising=True,
            denoise_h=12,
            enable_contrast_enhancement=True,
            clahe_clip_limit=4.0,
            enable_gamma_correction=False,
            gamma_value=1.0,
            enable_background_cleaning=True,
            background_threshold_block_size=9,
            background_threshold_c=2,
            enable_bilateral_filter=True,
            bilateral_d=11,
            bilateral_sigma_color=100.0,
            bilateral_sigma_space=100.0,
            enable_binarization=False,  # Output single enhanced grayscale image
            binarization_methods=[BinarizationMethod.ADAPTIVE_MEAN, BinarizationMethod.ADAPTIVE_GAUSSIAN],
        )

    @staticmethod
    def scanned_document_text_clarity() -> EnhancementConfig:
        """
        Text clarity focused preset for scanned documents
        Best for: Documents where text readability is the primary concern
        Output: Single enhanced grayscale image optimized for text clarity
        """
        return EnhancementConfig(
            document_type=DocumentType.SCANNED_DOCUMENT,
            upscale_method=UpscaleMethod.REALESRGAN,
            upscale_factor=2,
            enable_denoising=True,
            denoise_h=6,
            enable_contrast_enhancement=True,
            clahe_clip_limit=2.5,
            enable_gamma_correction=False,
            gamma_value=1.0,
            enable_background_cleaning=True,
            background_threshold_block_size=13,
            background_threshold_c=3,
            enable_bilateral_filter=True,
            bilateral_d=7,
            bilateral_sigma_color=60.0,
            bilateral_sigma_space=60.0,
            enable_binarization=False,  # Output single enhanced grayscale image
            binarization_methods=[BinarizationMethod.ADAPTIVE_GAUSSIAN],
        )

    @staticmethod
    def scanned_document_edge_preserving() -> EnhancementConfig:
        """
        🌟 NEW IMPROVED PRESET: Edge-preserving scanned document enhancement
        
        Uses latest improvements:
        - Non-aggressive thresholding to preserve font edges
        - Improved CLAHE without overexposure
        - Conservative text enhancement with edge preservation
        
        Best for: Documents where preserving original font quality is critical
        Output: Single enhanced grayscale image with preserved font edges
        """
        return EnhancementConfig(
            document_type=DocumentType.SCANNED_DOCUMENT,
            upscale_method=UpscaleMethod.REALESRGAN,
            upscale_factor=1,  # Skip upscaling to preserve original font quality
            enable_denoising=True,
            denoise_h=8,  # Moderate denoising
            enable_contrast_enhancement=True,
            clahe_clip_limit=2.0,  # Conservative CLAHE to prevent overexposure
            enable_gamma_correction=False,
            gamma_value=1.0,
            enable_background_cleaning=True,
            background_threshold_block_size=21,  # Larger block size for better context
            background_threshold_c=6,  # Conservative threshold
            enable_bilateral_filter=True,
            bilateral_d=9,  # Edge-preserving bilateral filter
            bilateral_sigma_color=75.0,
            bilateral_sigma_space=75.0,
            enable_binarization=False,  # Output single enhanced grayscale image
            binarization_methods=[BinarizationMethod.ADAPTIVE_GAUSSIAN],
        )

    @staticmethod
    def scanned_document_balanced() -> EnhancementConfig:
        """
        🎯 BALANCED PRESET: Gentle enhancement without over-processing
        
        Perfect balance between enhancement and preservation:
        - No AI upscaling to avoid artifacts
        - Light contrast enhancement
        - Gentle denoising
        - Preserves original document quality
        
        Best for: Most scanned documents where you want visible improvement without over-processing
        Output: Single enhanced image with balanced processing
        """
        return EnhancementConfig(
            document_type=DocumentType.SCANNED_DOCUMENT,
            upscale_method=UpscaleMethod.LANCZOS,  # Traditional upscaling, no AI
            upscale_factor=1,  # No upscaling to preserve original quality
            enable_denoising=True,
            denoise_h=5,  # Light denoising
            enable_contrast_enhancement=True,
            clahe_clip_limit=1.5,  # Gentle contrast enhancement
            enable_gamma_correction=False,
            gamma_value=1.0,
            enable_background_cleaning=True,
            background_threshold_block_size=31,  # Large block size for gentle cleaning
            background_threshold_c=8,  # Conservative threshold
            enable_bilateral_filter=False,  # No bilateral filter to avoid over-smoothing
            enable_binarization=False,  # Output single enhanced image
            binarization_methods=[BinarizationMethod.ADAPTIVE_GAUSSIAN],
        )

    @staticmethod
    def scanned_document_poor_quality() -> EnhancementConfig:
        """
        🔧 POOR QUALITY PRESET: Strong enhancement for very poor quality documents
        
        Aggressive enhancement without over-processing:
        - Traditional upscaling (2x) for better readability
        - Strong but controlled denoising
        - Robust contrast enhancement
        - Smart background cleaning
        - Gamma correction for brightness balance
        
        Best for: Very poor quality PDFs, faded documents, low-resolution scans
        Output: Significantly enhanced image with strong but controlled processing
        """
        return EnhancementConfig(
            document_type=DocumentType.SCANNED_DOCUMENT,
            upscale_method=UpscaleMethod.LANCZOS,  # Traditional upscaling to avoid AI artifacts
            upscale_factor=2,  # 2x upscaling for better readability
            enable_denoising=True,
            denoise_h=10,  # Strong denoising for poor quality
            enable_contrast_enhancement=True,
            clahe_clip_limit=2.5,  # Strong but controlled contrast
            enable_gamma_correction=True,
            gamma_value=1.3,  # Gamma correction for brightness balance
            enable_background_cleaning=True,
            background_threshold_block_size=15,  # Smaller block size for aggressive cleaning
            background_threshold_c=4,  # More aggressive threshold
            enable_bilateral_filter=True,
            bilateral_d=7,  # Edge-preserving smoothing
            bilateral_sigma_color=50.0,  # Controlled color smoothing
            bilateral_sigma_space=50.0,  # Controlled spatial smoothing
            enable_binarization=False,  # Output single enhanced image
            binarization_methods=[BinarizationMethod.ADAPTIVE_GAUSSIAN],
        )

    @staticmethod
    def scanned_document_text_boldness() -> EnhancementConfig:
        """
        🔤 GENTLE TEXT BOLDNESS PRESET: Controlled text thickening for faint text
        
        💡 BALANCED text enhancement that actually works:
        ✨ Gentle text detection with proper morphological operations
        ✨ Conservative text thickening that preserves text structure
        ✨ 2x upscaling for better readability without over-processing
        ✨ Controlled contrast and gamma for text darkening
        ✨ Smart binarization with careful morphological cleanup
        
        Best for: Documents with faint text that need gentle but effective enhancement
        Output: Text becomes noticeably thicker and more readable without artifacts
        """
        return EnhancementConfig(
            document_type=DocumentType.SCANNED_DOCUMENT,
            upscale_method=UpscaleMethod.LANCZOS,  # Traditional upscaling for text clarity
            upscale_factor=2,  # 2x upscaling for better readability
            enable_denoising=True,
            denoise_h=6,  # Moderate denoising to clean without destroying text
            enable_contrast_enhancement=True,
            clahe_clip_limit=2.8,  # Strong but controlled contrast
            enable_gamma_correction=True,
            gamma_value=1.3,  # Moderate gamma to darken text (triggers controlled thickening)
            enable_background_cleaning=True,
            background_threshold_block_size=15,  # Larger blocks for stable background detection
            background_threshold_c=4,  # Moderate background cleaning
            enable_bilateral_filter=False,  # Skip bilateral to preserve text sharpness
            enable_binarization=True,  # Enable binarization for text thickening
            binarization_methods=[
                BinarizationMethod.ADAPTIVE_GAUSSIAN,  # Primary text enhancement
                BinarizationMethod.OTSU                # Additional text boldness
            ],
        ) 