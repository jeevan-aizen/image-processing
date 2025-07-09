#!/usr/bin/env python3
"""
Command-line interface for AI Image Enhancer
"""

import argparse
import sys
import os
from typing import Optional

from . import AIImageEnhancer, EnhancementConfig, UpscaleMethod, BinarizationMethod, quick_enhance

def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(
        description="AI Image Enhancer - Advanced image preprocessing with Real-ESRGAN",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  ai-enhance input.jpg output.jpg                    # Quick enhancement
  ai-enhance input.jpg output.jpg --upscale 2        # 2x upscaling
  ai-enhance input.jpg output.jpg --no-ai            # No AI upscaling
  ai-enhance input.jpg output.jpg --no-binarization  # Skip binarization
  ai-enhance --batch input_dir output_dir            # Batch processing
        """
    )
    
    # Input/output arguments
    parser.add_argument('input', help='Input image file or directory (for batch mode)')
    parser.add_argument('output', help='Output image file or directory (for batch mode)')
    
    # Processing options
    parser.add_argument('--upscale', type=int, default=4, choices=[1, 2, 3, 4, 6, 8],
                       help='Upscaling factor (default: 4)')
    parser.add_argument('--no-ai', action='store_true', 
                       help='Disable AI upscaling, use traditional methods')
    parser.add_argument('--method', choices=['realesrgan', 'lanczos', 'bicubic'], 
                       default='realesrgan', help='Upscaling method (default: realesrgan)')
    
    # Enhancement options
    parser.add_argument('--no-denoise', action='store_true', 
                       help='Skip denoising step')
    parser.add_argument('--no-contrast', action='store_true', 
                       help='Skip contrast enhancement')
    parser.add_argument('--no-gamma', action='store_true', 
                       help='Skip gamma correction')
    parser.add_argument('--no-binarization', action='store_true', 
                       help='Skip binarization step')
    parser.add_argument('--gamma', type=float, default=1.2, 
                       help='Gamma correction value (default: 1.2)')
    
    # Batch processing
    parser.add_argument('--batch', action='store_true', 
                       help='Enable batch processing mode')
    parser.add_argument('--extensions', nargs='+', 
                       default=['jpg', 'jpeg', 'png', 'bmp', 'tiff'],
                       help='File extensions to process in batch mode')
    
    # Advanced options
    parser.add_argument('--model-path', type=str, 
                       help='Path to Real-ESRGAN model file')
    parser.add_argument('--tile-size', type=int, default=128,
                       help='Tile size for GPU processing (default: 128)')
    parser.add_argument('--gpu-memory', type=float, default=0.8,
                       help='GPU memory fraction to use (default: 0.8)')
    
    # Output options
    parser.add_argument('--quality', type=int, default=95, choices=range(1, 101),
                       help='JPEG quality for output (1-100, default: 95)')
    parser.add_argument('--all-variants', action='store_true',
                       help='Save all binarization variants')
    parser.add_argument('--quiet', action='store_true',
                       help='Reduce output verbosity')
    
    args = parser.parse_args()
    
    # Set up logging
    if args.quiet:
        import logging
        logging.basicConfig(level=logging.ERROR)
    
    # Quick mode for simple enhancement
    if not any([args.no_denoise, args.no_contrast, args.no_gamma, args.no_binarization, 
                args.model_path, args.tile_size != 128, args.gpu_memory != 0.8, 
                args.all_variants, args.batch]):
        
        print(f"Quick enhancing: {args.input} -> {args.output}")
        success = quick_enhance(
            args.input, 
            args.output, 
            upscale_factor=args.upscale,
            ai_upscaling=not args.no_ai
        )
        
        if success:
            print("✓ Enhancement completed successfully!")
            return 0
        else:
            print("✗ Enhancement failed!")
            return 1
    
    # Advanced mode with custom configuration
    try:
        # Map method names to enums
        method_map = {
            'realesrgan': UpscaleMethod.REALESRGAN,
            'lanczos': UpscaleMethod.LANCZOS,
            'bicubic': UpscaleMethod.BICUBIC,
        }
        
        # Create configuration
        config = EnhancementConfig(
            upscale_method=method_map[args.method] if not args.no_ai else UpscaleMethod.LANCZOS,
            upscale_factor=args.upscale,
            enable_denoising=not args.no_denoise,
            enable_contrast_enhancement=not args.no_contrast,
            enable_gamma_correction=not args.no_gamma,
            enable_binarization=not args.no_binarization,
            gamma_value=args.gamma,
            realesrgan_model_path=args.model_path,
            realesrgan_tile_size=args.tile_size,
            gpu_memory_fraction=args.gpu_memory,
        )
        
        # Initialize enhancer
        enhancer = AIImageEnhancer(config)
        
        if args.batch:
            # Batch processing
            print(f"Batch processing: {args.input} -> {args.output}")
            results = enhancer.batch_enhance(args.input, args.output, args.extensions)
            
            # Print results
            total = len(results)
            success_count = sum(1 for success in results.values() if success)
            
            print(f"\nBatch processing complete:")
            print(f"  Total files: {total}")
            print(f"  Successful: {success_count}")
            print(f"  Failed: {total - success_count}")
            
            if success_count < total:
                print("\nFailed files:")
                for filename, success in results.items():
                    if not success:
                        print(f"  - {filename}")
            
            return 0 if success_count == total else 1
            
        else:
            # Single file processing
            print(f"Enhancing: {args.input} -> {args.output}")
            
            # Check if input file exists
            if not os.path.exists(args.input):
                print(f"Error: Input file '{args.input}' not found!")
                return 1
            
            # Enhance image
            if args.all_variants:
                enhanced_images = enhancer.enhance_image_from_path(args.input, return_all_variants=True)
                
                # Save all variants
                base_name, ext = os.path.splitext(args.output)
                for i, variant in enumerate(enhanced_images):
                    variant_path = f"{base_name}_variant_{i+1}{ext}"
                    enhancer.save_enhanced_image(variant, variant_path)
                    print(f"  Saved variant {i+1}: {variant_path}")
                    
            else:
                enhanced_image = enhancer.enhance_image_from_path(args.input)
                enhancer.save_enhanced_image(enhanced_image, args.output)
                print(f"  Saved: {args.output}")
            
            print("✓ Enhancement completed successfully!")
            return 0
            
    except Exception as e:
        print(f"Error: {str(e)}")
        return 1

if __name__ == '__main__':
    sys.exit(main()) 