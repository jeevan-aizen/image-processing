#!/usr/bin/env python3
"""
Batch processing example for AI Image Enhancer
Demonstrates processing multiple images with different configurations
"""

import os
import sys
import argparse
import time
from pathlib import Path
from typing import List, Dict, Any
import json

# Add the parent directory to sys.path so we can import ai_image_enhancer
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai_image_enhancer import (
    AIImageEnhancer, EnhancementConfig, UpscaleMethod, BinarizationMethod,
    calculate_image_quality_score, is_image_file, get_image_info
)

def create_presets() -> Dict[str, EnhancementConfig]:
    """Create different enhancement presets for various use cases"""
    
    presets = {
        'fast': EnhancementConfig(
            upscale_method=UpscaleMethod.LANCZOS,
            upscale_factor=2,
            enable_denoising=False,
            enable_contrast_enhancement=True,
            enable_gamma_correction=False,
            enable_binarization=False
        ),
        
        'balanced': EnhancementConfig(
            upscale_method=UpscaleMethod.REALESRGAN,
            upscale_factor=4,
            enable_denoising=True,
            enable_contrast_enhancement=True,
            enable_gamma_correction=True,
            enable_binarization=True,
            binarization_methods=[BinarizationMethod.ADAPTIVE_GAUSSIAN]
        ),
        
        'quality': EnhancementConfig(
            upscale_method=UpscaleMethod.REALESRGAN,
            upscale_factor=4,
            enable_denoising=True,
            enable_contrast_enhancement=True,
            enable_gamma_correction=True,
            enable_binarization=True,
            gamma_value=1.3,
            clahe_clip_limit=4.0,
            denoise_h=15,
            binarization_methods=[
                BinarizationMethod.ADAPTIVE_GAUSSIAN,
                BinarizationMethod.OTSU
            ]
        ),
        
        'document': EnhancementConfig(
            upscale_method=UpscaleMethod.REALESRGAN,
            upscale_factor=4,
            enable_denoising=True,
            enable_contrast_enhancement=True,
            enable_gamma_correction=True,
            enable_binarization=True,
            gamma_value=1.4,
            clahe_clip_limit=5.0,
            clahe_tile_grid_size=(6, 6),
            denoise_h=20,
            binarization_methods=[
                BinarizationMethod.ADAPTIVE_GAUSSIAN,
                BinarizationMethod.ADAPTIVE_MEAN,
                BinarizationMethod.OTSU
            ]
        ),
        
        'photo': EnhancementConfig(
            upscale_method=UpscaleMethod.REALESRGAN,
            upscale_factor=4,
            enable_denoising=True,
            enable_contrast_enhancement=True,
            enable_gamma_correction=True,
            enable_binarization=False,  # No binarization for photos
            gamma_value=1.1,
            clahe_clip_limit=2.0,
            denoise_h=8
        )
    }
    
    return presets

def find_images(directory: Path, extensions: List[str]) -> List[Path]:
    """Find all image files in a directory"""
    images = []
    
    for ext in extensions:
        images.extend(directory.glob(f'*.{ext}'))
        images.extend(directory.glob(f'*.{ext.upper()}'))
    
    return sorted(images)

def process_batch(input_dir: Path, output_dir: Path, preset_name: str, 
                 extensions: List[str], max_files: int = None) -> Dict[str, Any]:
    """Process a batch of images with a specific preset"""
    
    print(f"\n{'='*60}")
    print(f"BATCH PROCESSING: {preset_name.upper()} PRESET")
    print(f"{'='*60}")
    
    # Find images
    image_files = find_images(input_dir, extensions)
    
    if max_files:
        image_files = image_files[:max_files]
    
    if not image_files:
        print(f"No image files found in {input_dir}")
        return {'preset': preset_name, 'files': 0, 'success': 0, 'total_time': 0}
    
    print(f"Found {len(image_files)} image files")
    
    # Create preset-specific output directory
    preset_output_dir = output_dir / preset_name
    preset_output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get configuration
    presets = create_presets()
    config = presets[preset_name]
    
    # Initialize enhancer
    enhancer = AIImageEnhancer(config)
    
    # Process files
    results = []
    start_time = time.time()
    
    for i, image_file in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}] Processing: {image_file.name}")
        
        file_start_time = time.time()
        
        try:
            # Load original image for analysis
            from ai_image_enhancer import load_image
            original_image = load_image(str(image_file))
            original_quality = calculate_image_quality_score(original_image)
            original_info = get_image_info(original_image)
            
            # Enhance image
            if config.enable_binarization and len(config.binarization_methods) > 1:
                # Multiple variants
                enhanced_variants = enhancer.enhance_image_from_path(str(image_file), return_all_variants=True)
                
                # Save best variant (highest quality)
                best_variant = None
                best_quality = 0
                
                for j, variant in enumerate(enhanced_variants):
                    quality = calculate_image_quality_score(variant)
                    if quality > best_quality:
                        best_quality = quality
                        best_variant = variant
                
                enhanced_image = best_variant
                enhanced_quality = best_quality
                
                # Save all variants
                base_name = image_file.stem
                for j, variant in enumerate(enhanced_variants):
                    method_name = config.binarization_methods[j].value
                    variant_path = preset_output_dir / f"{base_name}_{method_name}.png"
                    enhancer.save_enhanced_image(variant, str(variant_path))
                
            else:
                # Single enhanced image
                enhanced_image = enhancer.enhance_image_from_path(str(image_file))
                enhanced_quality = calculate_image_quality_score(enhanced_image)
            
            # Save main enhanced image
            output_path = preset_output_dir / f"{image_file.stem}_enhanced.png"
            enhancer.save_enhanced_image(enhanced_image, str(output_path))
            
            # Calculate processing time
            processing_time = time.time() - file_start_time
            
            # Store results
            enhanced_info = get_image_info(enhanced_image)
            
            result = {
                'filename': image_file.name,
                'success': True,
                'processing_time': processing_time,
                'original_quality': original_quality,
                'enhanced_quality': enhanced_quality,
                'improvement': enhanced_quality - original_quality,
                'original_size': f"{original_info['width']}x{original_info['height']}",
                'enhanced_size': f"{enhanced_info['width']}x{enhanced_info['height']}",
                'output_path': str(output_path)
            }
            
            results.append(result)
            
            print(f"  ✓ Success (quality: {original_quality:.1f} → {enhanced_quality:.1f}, "
                  f"time: {processing_time:.1f}s)")
            
        except Exception as e:
            processing_time = time.time() - file_start_time
            result = {
                'filename': image_file.name,
                'success': False,
                'processing_time': processing_time,
                'error': str(e)
            }
            results.append(result)
            print(f"  ✗ Failed: {e}")
    
    total_time = time.time() - start_time
    success_count = sum(1 for r in results if r['success'])
    
    # Calculate statistics
    successful_results = [r for r in results if r['success']]
    if successful_results:
        avg_improvement = sum(r['improvement'] for r in successful_results) / len(successful_results)
        avg_processing_time = sum(r['processing_time'] for r in successful_results) / len(successful_results)
    else:
        avg_improvement = 0
        avg_processing_time = 0
    
    batch_result = {
        'preset': preset_name,
        'files': len(image_files),
        'success': success_count,
        'failed': len(image_files) - success_count,
        'total_time': total_time,
        'avg_processing_time': avg_processing_time,
        'avg_improvement': avg_improvement,
        'results': results
    }
    
    # Print summary
    print(f"\n{preset_name.upper()} PRESET SUMMARY:")
    print(f"  Files processed: {len(image_files)}")
    print(f"  Successful: {success_count}")
    print(f"  Failed: {len(image_files) - success_count}")
    print(f"  Total time: {total_time:.1f}s")
    print(f"  Average processing time: {avg_processing_time:.1f}s per file")
    print(f"  Average quality improvement: {avg_improvement:.1f}")
    
    return batch_result

def save_report(results: List[Dict[str, Any]], output_dir: Path):
    """Save processing report as JSON"""
    
    report_path = output_dir / 'batch_processing_report.json'
    
    with open(report_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nDetailed report saved to: {report_path}")

def main():
    parser = argparse.ArgumentParser(
        description='Batch processing example for AI Image Enhancer',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Available presets:
  fast      - Quick processing with basic upscaling
  balanced  - Good balance of quality and speed
  quality   - High quality with all enhancements
  document  - Optimized for text documents
  photo     - Optimized for photographs

Examples:
  python batch_processing.py images/ output/ --preset balanced
  python batch_processing.py images/ output/ --preset quality --max-files 10
  python batch_processing.py images/ output/ --all-presets
        """
    )
    
    parser.add_argument('input_dir', help='Input directory containing images')
    parser.add_argument('output_dir', help='Output directory for enhanced images')
    parser.add_argument('--preset', choices=['fast', 'balanced', 'quality', 'document', 'photo'],
                       default='balanced', help='Enhancement preset to use')
    parser.add_argument('--all-presets', action='store_true',
                       help='Test all presets on the same images')
    parser.add_argument('--max-files', type=int, help='Maximum number of files to process')
    parser.add_argument('--extensions', nargs='+', 
                       default=['jpg', 'jpeg', 'png', 'bmp', 'tiff'],
                       help='File extensions to process')
    
    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    
    # Validate input
    if not input_dir.exists():
        print(f"Error: Input directory '{input_dir}' not found!")
        return 1
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("AI Image Enhancer - Batch Processing Example")
    print("=" * 60)
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    
    # Process images
    all_results = []
    
    if args.all_presets:
        # Test all presets
        presets = ['fast', 'balanced', 'quality', 'document', 'photo']
        print(f"Testing all presets: {', '.join(presets)}")
        
        for preset in presets:
            result = process_batch(input_dir, output_dir, preset, args.extensions, args.max_files)
            all_results.append(result)
    else:
        # Single preset
        result = process_batch(input_dir, output_dir, args.preset, args.extensions, args.max_files)
        all_results.append(result)
    
    # Final summary
    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")
    
    total_files = 0
    total_success = 0
    total_time = 0
    
    for result in all_results:
        total_files += result['files']
        total_success += result['success']
        total_time += result['total_time']
        
        print(f"{result['preset'].upper()} preset:")
        print(f"  Success rate: {result['success']}/{result['files']} ({result['success']/result['files']*100:.1f}%)")
        print(f"  Avg improvement: {result['avg_improvement']:.1f}")
        print(f"  Avg time per file: {result['avg_processing_time']:.1f}s")
    
    print(f"\nOverall:")
    print(f"  Total files processed: {total_files}")
    print(f"  Total successful: {total_success}")
    print(f"  Total time: {total_time:.1f}s")
    print(f"  Overall success rate: {total_success/total_files*100:.1f}%")
    
    # Save detailed report
    save_report(all_results, output_dir)
    
    print(f"\nEnhanced images saved to: {output_dir}")
    print("Batch processing completed!")
    
    return 0

if __name__ == '__main__':
    sys.exit(main()) 