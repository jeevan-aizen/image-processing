#!/usr/bin/env python3
"""
Basic usage example for AI Image Enhancer
"""

import os
import sys
import argparse

# Add the parent directory to sys.path so we can import ai_image_enhancer
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai_image_enhancer import AIImageEnhancer, EnhancementConfig, quick_enhance

def main():
    parser = argparse.ArgumentParser(description='Basic AI Image Enhancer example')
    parser.add_argument('input_image', help='Path to input image')
    parser.add_argument('output_image', help='Path to output image')
    args = parser.parse_args()
    
    input_path = args.input_image
    output_path = args.output_image
    
    # Check if input exists
    if not os.path.exists(input_path):
        print(f"Error: Input image '{input_path}' not found!")
        return 1
    
    print("AI Image Enhancer - Basic Usage Example")
    print("=" * 50)
    
    # Method 1: Quick enhancement (one-liner)
    print("\n1. Quick Enhancement (recommended for beginners):")
    print("-" * 30)
    
    quick_output = output_path.replace('.', '_quick.')
    print(f"Enhancing {input_path} -> {quick_output}")
    
    success = quick_enhance(input_path, quick_output, upscale_factor=4)
    
    if success:
        print("✓ Quick enhancement completed successfully!")
    else:
        print("✗ Quick enhancement failed!")
        
    # Method 2: Basic configuration
    print("\n2. Basic Configuration:")
    print("-" * 30)
    
    config = EnhancementConfig(
        upscale_factor=4,
        enable_denoising=True,
        enable_contrast_enhancement=True,
        enable_gamma_correction=True,
        enable_binarization=True
    )
    
    enhancer = AIImageEnhancer(config)
    
    try:
        print(f"Processing {input_path}...")
        enhanced_image = enhancer.enhance_image_from_path(input_path)
        enhancer.save_enhanced_image(enhanced_image, output_path)
        print(f"✓ Enhanced image saved to: {output_path}")
        
        # Show some basic info about the enhanced image
        from ai_image_enhancer import get_image_info, calculate_image_quality_score
        
        info = get_image_info(enhanced_image)
        quality = calculate_image_quality_score(enhanced_image)
        
        print(f"\nEnhanced Image Info:")
        print(f"  Size: {info['width']}x{info['height']} pixels")
        print(f"  Color mode: {info['color_mode']}")
        print(f"  Quality score: {quality:.1f}/100")
        
    except Exception as e:
        print(f"✗ Enhancement failed: {e}")
        return 1
    
    print("\n" + "=" * 50)
    print("Example completed successfully!")
    print("Try the other examples in this directory for more advanced usage.")
    
    return 0

if __name__ == '__main__':
    sys.exit(main()) 