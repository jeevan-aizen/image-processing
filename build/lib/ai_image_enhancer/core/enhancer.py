#!/usr/bin/env python3
"""
AI Image Enhancer - Advanced image preprocessing library
Combines Real-ESRGAN AI upscaling with traditional image processing techniques
"""

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import os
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
            
            # Use provided model path or default
            model_path = self.config.realesrgan_model_path
            if not model_path:
                # Try common locations
                possible_paths = [
                    'RealESRGAN_x4plus.pth',
                    './models/RealESRGAN_x4plus.pth',
                    os.path.expanduser('~/.cache/realesrgan/RealESRGAN_x4plus.pth')
                ]
                
                for path in possible_paths:
                    if os.path.exists(path):
                        model_path = path
                        break
            
            if not model_path or not os.path.exists(model_path):
                logger.warning("Real-ESRGAN model not found. Download from: https://github.com/xinntao/Real-ESRGAN/releases")
                return
            
            logger.info(f"Using Real-ESRGAN model: {model_path}")
            
            # Initialize model
            model = RRDBNet(
                num_in_ch=3, 
                num_out_ch=3, 
                num_feat=64, 
                num_block=23, 
                num_grow_ch=32, 
                scale=self.config.upscale_factor
            )
            
            # Initialize RealESRGANer
            self.realesrgan_upsampler = RealESRGANer(
                scale=self.config.upscale_factor,
                model_path=model_path,
                model=model,
                tile=self.config.realesrgan_tile_size,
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
                pil_image = Image.fromarray(image, mode='L')
            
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
    
    def _binarize_image(self, image: np.ndarray) -> List[np.ndarray]:
        """
        Apply various binarization techniques
        
        Args:
            image: Input image as numpy array
            
        Returns:
            List of binarized images
        """
        if not self.config.enable_binarization:
            return [image]
            
        results = []
        
        for method in self.config.binarization_methods:
            try:
                if method == BinarizationMethod.ADAPTIVE_GAUSSIAN:
                    binary = cv2.adaptiveThreshold(
                        image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 2
                    )
                elif method == BinarizationMethod.ADAPTIVE_MEAN:
                    binary = cv2.adaptiveThreshold(
                        image, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, 2
                    )
                elif method == BinarizationMethod.OTSU:
                    _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                elif method == BinarizationMethod.GLOBAL_THRESHOLD:
                    _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
                else:
                    continue
                    
                results.append(binary)
                
            except Exception as e:
                logger.warning(f"Binarization method {method} failed: {e}")
                continue
        
        return results if results else [image]
    
    def _apply_morphological_cleanup(self, images: List[np.ndarray]) -> List[np.ndarray]:
        """
        Apply morphological operations for cleanup
        
        Args:
            images: List of input images
            
        Returns:
            List of cleaned images
        """
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        cleaned_images = []
        
        for img in images:
            try:
                # Remove noise and fill gaps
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
        Enhance image from file path
        
        Args:
            image_path: Path to input image file
            return_all_variants: If True, returns all binarized variants
            
        Returns:
            Enhanced image(s) as numpy array(s)
        """
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image from {image_path}")
            
            # Convert BGR to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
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
                pil_image = Image.fromarray(enhanced_image, mode='L')
            else:
                pil_image = Image.fromarray(enhanced_image)
            
            pil_image.save(output_path)
            logger.info(f"Enhanced image saved to: {output_path}")
            
        except Exception as e:
            logger.error(f"Error saving enhanced image: {e}")
            raise
    
    def batch_enhance(self, input_dir: str, output_dir: str, file_extensions: List[str] = None) -> Dict[str, bool]:
        """
        Batch enhance all images in a directory
        
        Args:
            input_dir: Directory containing input images
            output_dir: Directory to save enhanced images
            file_extensions: List of file extensions to process (default: ['jpg', 'jpeg', 'png', 'bmp'])
            
        Returns:
            Dictionary mapping file names to success status
        """
        if file_extensions is None:
            file_extensions = ['jpg', 'jpeg', 'png', 'bmp', 'tiff', 'tif']
        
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