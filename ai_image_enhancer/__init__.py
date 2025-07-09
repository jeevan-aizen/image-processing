#!/usr/bin/env python3
"""
AI Image Enhancer - Advanced image preprocessing library
Combines Real-ESRGAN AI upscaling with traditional image processing techniques

This library provides powerful image enhancement capabilities including:
- AI-powered upscaling with Real-ESRGAN
- Advanced denoising and contrast enhancement
- Multiple binarization techniques
- Morphological operations
- Batch processing capabilities
- Utility functions for image manipulation

Usage:
    from ai_image_enhancer import AIImageEnhancer, EnhancementConfig
    
    # Simple usage
    enhancer = AIImageEnhancer()
    enhanced_image = enhancer.enhance_image_from_path('input.jpg')
    
    # With custom config
    config = EnhancementConfig(upscale_factor=2, enable_binarization=False)
    enhancer = AIImageEnhancer(config)
    enhanced_image = enhancer.enhance_image(image_array)
"""

from .core.enhancer import AIImageEnhancer, EnhancementConfig, UpscaleMethod, BinarizationMethod, DocumentType, PresetConfigs
from .utils.image_utils import (
    load_image, save_image, resize_image, convert_to_grayscale,
    calculate_image_quality_score, create_image_grid, detect_text_regions,
    enhance_text_regions, get_supported_formats, is_image_file, get_image_info
)

__version__ = "1.0.0"
__author__ = "AI Image Enhancer Team"
__description__ = "Advanced AI-powered image enhancement library"

# Export main classes and functions
__all__ = [
    # Main classes
    'AIImageEnhancer',
    'EnhancementConfig',
    'UpscaleMethod',
    'BinarizationMethod',
    'DocumentType',
    'PresetConfigs',
    
    # Utility functions
    'load_image',
    'save_image',
    'resize_image',
    'convert_to_grayscale',
    'calculate_image_quality_score',
    'create_image_grid',
    'detect_text_regions',
    'enhance_text_regions',
    'get_supported_formats',
    'is_image_file',
    'get_image_info'
]

# Quick start function
def quick_enhance(input_path: str, output_path: str, upscale_factor: int = 4, 
                 ai_upscaling: bool = True) -> bool:
    """
    Quick enhancement function for simple use cases
    
    Args:
        input_path: Path to input image
        output_path: Path to save enhanced image
        upscale_factor: Upscaling factor (default: 4)
        ai_upscaling: Use AI upscaling if available (default: True)
        
    Returns:
        True if successful, False otherwise
    """
    try:
        # Create config
        config = EnhancementConfig(
            upscale_factor=upscale_factor,
            upscale_method=UpscaleMethod.REALESRGAN if ai_upscaling else UpscaleMethod.LANCZOS
        )
        
        # Initialize enhancer
        enhancer = AIImageEnhancer(config)
        
        # Enhance image
        enhanced_image = enhancer.enhance_image_from_path(input_path)
        
        # Save result
        enhancer.save_enhanced_image(enhanced_image, output_path)
        
        return True
        
    except Exception:
        return False

# Add quick_enhance to exports
__all__.append('quick_enhance')

# Smart enhancement function
def smart_enhance(input_path: str, output_path: str = None) -> dict:
    """
    Smart enhancement that automatically assesses image quality and chooses the best approach
    
    Args:
        input_path: Path to input image
        output_path: Path to save enhanced image (optional)
        
    Returns:
        Dictionary with assessment results and action taken
    """
    try:
        enhancer = AIImageEnhancer()
        return enhancer.smart_enhance(input_path, output_path)
    except Exception as e:
        return {
            'assessment': {'recommendation': 'ERROR', 'reason': str(e)},
            'action_taken': 'ERROR',
            'output_path': None,
            'processing_time': 0
        }

# Add smart_enhance to exports
__all__.append('smart_enhance')

