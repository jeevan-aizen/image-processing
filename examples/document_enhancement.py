#!/usr/bin/env python3
"""
Document enhancement example for OCR preprocessing
Optimized for text documents, receipts, and forms
"""

import os
import sys
import argparse
from pathlib import Path

# Add the parent directory to sys.path so we can import ai_image_enhancer
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai_image_enhancer import (
    AIImageEnhancer, EnhancementConfig, UpscaleMethod, BinarizationMethod,
    calculate_image_quality_score, create_image_grid, detect_text_regions
)

def create_document_config(aggressive_enhancement=False):
    """Create configuration optimized for document processing"""
    
    if aggressive_enhancement:
        # For very poor quality documents
        config = EnhancementConfig(
            upscale_method=UpscaleMethod.REALESRGAN,
            upscale_factor=4,
            enable_denoising=True,
            enable_contrast_enhancement=True,
            enable_gamma_correction=True,
            enable_binarization=True,
            
            # Aggressive settings
            gamma_value=1.3,  # Higher gamma for better text clarity
            clahe_clip_limit=4.0,  # More aggressive contrast
            clahe_tile_grid_size=(6, 6),  # Smaller tiles for local enhancement
            denoise_h=15,  # Stronger denoising
            
            # Use all binarization methods
            binarization_methods=[
                BinarizationMethod.ADAPTIVE_GAUSSIAN,
                BinarizationMethod.ADAPTIVE_MEAN,
                BinarizationMethod.OTSU,
                BinarizationMethod.GLOBAL_THRESHOLD
            ]
        )
    else:
        # For normal quality documents
        config = EnhancementConfig(
            upscale_method=UpscaleMethod.REALESRGAN,
            upscale_factor=4,
            enable_denoising=True,
            enable_contrast_enhancement=True,
            enable_gamma_correction=True,
            enable_binarization=True,
            
            # Moderate settings
            gamma_value=1.2,
            clahe_clip_limit=3.0,
            clahe_tile_grid_size=(8, 8),
            denoise_h=10,
            
            # Primary binarization methods
            binarization_methods=[
                BinarizationMethod.ADAPTIVE_GAUSSIAN,
                BinarizationMethod.OTSU
            ]
        )
    
    return config

def enhance_document(input_path, output_dir, aggressive=False):
    """Enhance a document image for OCR"""
    
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    print(f"Processing document: {input_path.name}")
    print(f"Output directory: {output_dir}")
    print(f"Aggressive enhancement: {aggressive}")
    print("-" * 50)
    
    # Create configuration
    config = create_document_config(aggressive)
    enhancer = AIImageEnhancer(config)
    
    try:
        # Load and analyze original image
        from ai_image_enhancer import load_image
        original_image = load_image(str(input_path))
        
        original_quality = calculate_image_quality_score(original_image)
        text_regions = detect_text_regions(original_image)
        
        print(f"Original image analysis:")
        print(f"  Quality score: {original_quality:.1f}/100")
        print(f"  Text regions found: {len(text_regions)}")
        
        # Enhance with all variants
        print(f"\nEnhancing with {len(config.binarization_methods)} binarization methods...")
        enhanced_variants = enhancer.enhance_image_from_path(str(input_path), return_all_variants=True)
        
        print(f"Generated {len(enhanced_variants)} variants")
        
        # Save all variants
        base_name = input_path.stem
        results = []
        
        for i, variant in enumerate(enhanced_variants):
            method_name = config.binarization_methods[i].value
            variant_path = output_dir / f"{base_name}_{method_name}.png"
            
            enhancer.save_enhanced_image(variant, str(variant_path))
            
            # Calculate quality score for this variant
            quality = calculate_image_quality_score(variant)
            results.append({
                'method': method_name,
                'path': variant_path,
                'quality': quality,
                'image': variant
            })
            
            print(f"  Saved {method_name}: {variant_path.name} (quality: {quality:.1f})")
        
        # Find best variant
        best_variant = max(results, key=lambda x: x['quality'])
        best_path = output_dir / f"{base_name}_best.png"
        enhancer.save_enhanced_image(best_variant['image'], str(best_path))
        
        print(f"\nBest variant: {best_variant['method']} (quality: {best_variant['quality']:.1f})")
        print(f"Best variant saved as: {best_path.name}")
        
        # Create comparison grid
        print(f"\nCreating comparison grid...")
        grid_images = [original_image] + [r['image'] for r in results]
        grid = create_image_grid(grid_images, grid_size=(2, 3), padding=20)
        
        grid_path = output_dir / f"{base_name}_comparison.png"
        enhancer.save_enhanced_image(grid, str(grid_path))
        print(f"Comparison grid saved as: {grid_path.name}")
        
        # Performance summary
        print(f"\nPerformance Summary:")
        print(f"  Original quality: {original_quality:.1f}")
        print(f"  Best enhanced quality: {best_variant['quality']:.1f}")
        print(f"  Improvement: {best_variant['quality'] - original_quality:.1f}")
        
        # Method ranking
        print(f"\nMethod Ranking:")
        sorted_results = sorted(results, key=lambda x: x['quality'], reverse=True)
        for i, result in enumerate(sorted_results, 1):
            print(f"  {i}. {result['method']}: {result['quality']:.1f}")
        
        return best_path
        
    except Exception as e:
        print(f"Error processing document: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(
        description='Document enhancement for OCR preprocessing',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python document_enhancement.py invoice.jpg output/
  python document_enhancement.py receipt.png output/ --aggressive
  python document_enhancement.py --batch documents/ output/
        """
    )
    
    parser.add_argument('input', help='Input image file or directory (for batch mode)')
    parser.add_argument('output', help='Output directory')
    parser.add_argument('--aggressive', action='store_true', 
                       help='Use aggressive enhancement for very poor quality documents')
    parser.add_argument('--batch', action='store_true',
                       help='Process all images in input directory')
    parser.add_argument('--extensions', nargs='+', 
                       default=['jpg', 'jpeg', 'png', 'bmp', 'tiff'],
                       help='File extensions to process in batch mode')
    
    args = parser.parse_args()
    
    print("AI Image Enhancer - Document Enhancement Example")
    print("=" * 60)
    
    if args.batch:
        # Batch processing
        input_dir = Path(args.input)
        output_dir = Path(args.output)
        
        if not input_dir.exists():
            print(f"Error: Input directory '{input_dir}' not found!")
            return 1
        
        # Find all image files
        image_files = []
        for ext in args.extensions:
            image_files.extend(input_dir.glob(f'*.{ext}'))
            image_files.extend(input_dir.glob(f'*.{ext.upper()}'))
        
        if not image_files:
            print(f"No image files found in '{input_dir}'")
            return 1
        
        print(f"Found {len(image_files)} image files")
        print(f"Processing with aggressive enhancement: {args.aggressive}")
        
        success_count = 0
        for i, image_file in enumerate(image_files, 1):
            print(f"\n[{i}/{len(image_files)}] Processing: {image_file.name}")
            
            # Create subdirectory for this image
            image_output_dir = output_dir / image_file.stem
            
            result = enhance_document(image_file, image_output_dir, args.aggressive)
            
            if result:
                success_count += 1
                print(f"✓ Successfully processed {image_file.name}")
            else:
                print(f"✗ Failed to process {image_file.name}")
        
        print(f"\n" + "=" * 60)
        print(f"Batch processing complete:")
        print(f"  Total files: {len(image_files)}")
        print(f"  Successful: {success_count}")
        print(f"  Failed: {len(image_files) - success_count}")
        
    else:
        # Single file processing
        input_path = Path(args.input)
        output_dir = Path(args.output)
        
        if not input_path.exists():
            print(f"Error: Input file '{input_path}' not found!")
            return 1
        
        result = enhance_document(input_path, output_dir, args.aggressive)
        
        if result:
            print(f"\n✓ Document enhancement completed successfully!")
            print(f"Best result saved to: {result}")
        else:
            print(f"\n✗ Document enhancement failed!")
            return 1
    
    return 0

if __name__ == '__main__':
    sys.exit(main()) 