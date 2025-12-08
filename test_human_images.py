#!/usr/bin/env python3
"""
👨‍👩‍👧‍👦 HUMAN IMAGE TESTING SCRIPT
Test the AI Image Enhancement Library specifically for human images in PNG format
Demonstrates photo enhancement capabilities beyond document processing
"""

import os
import sys
import time
import argparse
from pathlib import Path

# Add the library to path
sys.path.insert(0, '/root/jeevan/ai-image-enhancer')

from ai_image_enhancer.core.enhancer import AIImageEnhancer, PresetConfigs, EnhancementConfig, UpscaleMethod, DocumentType
from ai_image_enhancer.utils.image_utils import load_image, save_image, calculate_image_quality_score, get_image_info
import cv2
import numpy as np

def test_human_image_enhancement(image_path, output_dir="human_image_test_results"):
    """Test human image enhancement with PNG format support"""
    
    print("👨‍👩‍👧‍👦 HUMAN IMAGE ENHANCEMENT TEST")
    print("=" * 60)
    print(f"📸 Input Image: {image_path}")
    print(f"📁 Output Directory: {output_dir}")
    print(f"🎨 Optimized for: Human photos, portraits, people images")
    print("=" * 60)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"❌ Image file not found: {image_path}")
        return False
    
    # Verify it's a PNG file
    if not image_path.lower().endswith('.png'):
        print("⚠️  Warning: Input is not a PNG file, but library supports all formats")
    
    try:
        # Load and analyze original image
        print("🔍 Step 1: Loading and analyzing human image...")
        original_image = load_image(image_path)
        original_quality = calculate_image_quality_score(original_image)
        image_info = get_image_info(original_image)
        
        print(f"   📊 Original Quality Score: {original_quality:.1f}")
        print(f"   📐 Image Dimensions: {image_info['width']}x{image_info['height']}")
        print(f"   🎨 Color Mode: {image_info['color_mode']}")
        print(f"   💾 File Size: {image_info['size_bytes'] / 1024:.1f} KB")
        
        # Save original for comparison
        original_output = os.path.join(output_dir, "1_original.png")
        save_image(original_image, original_output)
        print(f"   ✅ Original saved: {original_output}")
        
        # Test different enhancement approaches for human images
        enhancement_configs = [
            ("photo_standard", PresetConfigs.photo_standard(), "🌟 Standard photo enhancement with AI upscaling"),
            ("photo_gentle", _create_gentle_photo_config(), "🌸 Gentle enhancement preserving skin tones"),
            ("photo_portrait", _create_portrait_config(), "👤 Portrait-optimized enhancement"),
            ("photo_high_quality", _create_high_quality_config(), "💎 High-quality enhancement with edge preservation"),
            ("photo_skin_friendly", _create_skin_friendly_config(), "🌺 Skin-friendly enhancement")
        ]
        
        enhanced_results = []
        
        for preset_name, config, description in enhancement_configs:
            print(f"\n🎛️ Step 2: Testing {preset_name} preset...")
            print(f"   {description}")
            
            # Create enhancer with photo-specific config
            enhancer = AIImageEnhancer(config)
            
            # Display GPU info if available
            if hasattr(enhancer, 'torch') and enhancer.torch and enhancer.torch.cuda.is_available():
                print(f"   🚀 GPU: {enhancer.torch.cuda.get_device_name(0)}")
            
            # Enhance the image
            print("   🔄 Processing...")
            start_time = time.time()
            enhanced_image = enhancer.enhance_image(original_image)
            processing_time = time.time() - start_time
            
            # Calculate enhanced quality
            enhanced_quality = calculate_image_quality_score(enhanced_image)
            improvement = ((enhanced_quality - original_quality) / original_quality) * 100
            
            print(f"   📊 Enhanced Quality Score: {enhanced_quality:.1f}")
            print(f"   📈 Quality Improvement: {improvement:+.1f}%")
            print(f"   ⏱️ Processing Time: {processing_time:.2f}s")
            
            # Save enhanced image
            enhanced_output = os.path.join(output_dir, f"2_enhanced_{preset_name}.png")
            save_image(enhanced_image, enhanced_output)
            print(f"   ✅ Enhanced saved: {enhanced_output}")
            
            enhanced_results.append({
                'preset': preset_name,
                'description': description,
                'quality_improvement': improvement,
                'processing_time': processing_time,
                'output_path': enhanced_output
            })
        
        # Create comparison grid
        print(f"\n🖼️ Step 3: Creating comparison grid...")
        _create_comparison_grid(output_dir, original_image, enhanced_results)
        
        # Generate detailed report
        _create_human_image_report(output_dir, image_path, original_quality, enhanced_results)
        
        print("\n🎉 HUMAN IMAGE ENHANCEMENT COMPLETE!")
        print("=" * 60)
        print("📸 Results Summary:")
        for result in enhanced_results:
            print(f"   {result['preset']}: {result['quality_improvement']:+.1f}% improvement")
        
        best_result = max(enhanced_results, key=lambda x: x['quality_improvement'])
        print(f"\n🏆 Best Enhancement: {best_result['preset']} ({best_result['quality_improvement']:+.1f}%)")
        print(f"📁 All results saved in: {output_dir}")
        
        return True
        
    except Exception as e:
        print(f"❌ Enhancement failed: {e}")
        return False

def test_png_specific_features(image_path, output_dir="png_feature_test"):
    """Test PNG-specific features like transparency handling"""
    
    print("\n🔍 PNG-SPECIFIC FEATURES TEST")
    print("=" * 50)
    
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # Load image
        original_image = load_image(image_path)
        
        # Test transparency handling if PNG has alpha channel
        if len(original_image.shape) == 3 and original_image.shape[2] == 4:
            print("🌈 PNG with transparency detected!")
            
            # Extract alpha channel
            alpha_channel = original_image[:, :, 3]
            rgb_image = original_image[:, :, :3]
            
            # Enhance RGB part
            enhancer = AIImageEnhancer(PresetConfigs.photo_standard())
            enhanced_rgb = enhancer.enhance_image(rgb_image)
            
            # Recombine with alpha
            enhanced_rgba = np.dstack([enhanced_rgb, alpha_channel])
            
            # Save with transparency preserved
            transparency_output = os.path.join(output_dir, "enhanced_with_transparency.png")
            save_image(enhanced_rgba, transparency_output)
            print(f"   ✅ Enhanced with transparency: {transparency_output}")
            
        else:
            print("📸 Standard PNG without transparency")
            
        # Test lossless PNG output
        enhancer = AIImageEnhancer(_create_lossless_config())
        enhanced_lossless = enhancer.enhance_image(original_image)
        
        lossless_output = os.path.join(output_dir, "enhanced_lossless.png")
        save_image(enhanced_lossless, lossless_output)
        print(f"   ✅ Lossless enhancement: {lossless_output}")
        
    except Exception as e:
        print(f"❌ PNG features test failed: {e}")

def test_human_image_batch(input_dir, output_dir="batch_human_test"):
    """Test batch processing of human images"""
    
    print("\n👥 BATCH HUMAN IMAGE PROCESSING TEST")
    print("=" * 50)
    
    # Find PNG files
    png_files = list(Path(input_dir).glob("*.png")) + list(Path(input_dir).glob("*.PNG"))
    
    if not png_files:
        print("❌ No PNG files found in directory")
        return
    
    print(f"📸 Found {len(png_files)} PNG files")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Use photo-optimized config for batch processing
    enhancer = AIImageEnhancer(PresetConfigs.photo_standard())
    
    results = []
    
    for i, png_file in enumerate(png_files, 1):
        print(f"\n📷 Processing {i}/{len(png_files)}: {png_file.name}")
        
        try:
            # Load and enhance
            original_image = load_image(str(png_file))
            original_quality = calculate_image_quality_score(original_image)
            
            start_time = time.time()
            enhanced_image = enhancer.enhance_image(original_image)
            processing_time = time.time() - start_time
            
            enhanced_quality = calculate_image_quality_score(enhanced_image)
            improvement = ((enhanced_quality - original_quality) / original_quality) * 100
            
            # Save result
            output_path = os.path.join(output_dir, f"enhanced_{png_file.name}")
            save_image(enhanced_image, output_path)
            
            results.append({
                'file': png_file.name,
                'improvement': improvement,
                'time': processing_time
            })
            
            print(f"   📊 {original_quality:.1f} → {enhanced_quality:.1f} ({improvement:+.1f}%)")
            
        except Exception as e:
            print(f"   ❌ Failed: {e}")
    
    # Summary
    if results:
        avg_improvement = sum(r['improvement'] for r in results) / len(results)
        avg_time = sum(r['time'] for r in results) / len(results)
        
        print(f"\n🏆 BATCH PROCESSING SUMMARY")
        print(f"   📸 Images processed: {len(results)}")
        print(f"   📈 Average improvement: {avg_improvement:+.1f}%")
        print(f"   ⏱️ Average time: {avg_time:.2f}s per image")

def _create_gentle_photo_config():
    """Create gentle enhancement config for human photos"""
    return EnhancementConfig(
        document_type=DocumentType.PHOTO,
        upscale_method=UpscaleMethod.REALESRGAN,
        upscale_factor=2,  # Gentle upscaling
        enable_denoising=True,
        denoise_h=5,  # Light denoising
        enable_contrast_enhancement=True,
        clahe_clip_limit=2.0,  # Gentle contrast
        enable_gamma_correction=True,
        gamma_value=1.1,  # Subtle gamma
        enable_binarization=False,  # No binarization for photos
        enable_background_cleaning=False,  # No background cleaning
        enable_bilateral_filter=True,
        bilateral_d=7,
        bilateral_sigma_color=50.0,
        bilateral_sigma_space=50.0,
    )

def _create_portrait_config():
    """Create portrait-optimized config"""
    return EnhancementConfig(
        document_type=DocumentType.PHOTO,
        upscale_method=UpscaleMethod.REALESRGAN,
        upscale_factor=3,
        enable_denoising=True,
        denoise_h=7,
        enable_contrast_enhancement=True,
        clahe_clip_limit=2.5,
        enable_gamma_correction=True,
        gamma_value=1.15,
        enable_binarization=False,
        enable_background_cleaning=False,
        enable_bilateral_filter=True,
        bilateral_d=9,
        bilateral_sigma_color=75.0,
        bilateral_sigma_space=75.0,
    )

def _create_high_quality_config():
    """Create high-quality enhancement config"""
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
        enable_binarization=False,
        enable_background_cleaning=False,
        enable_bilateral_filter=True,
        bilateral_d=11,
        bilateral_sigma_color=100.0,
        bilateral_sigma_space=100.0,
    )

def _create_skin_friendly_config():
    """Create skin-friendly enhancement config"""
    return EnhancementConfig(
        document_type=DocumentType.PHOTO,
        upscale_method=UpscaleMethod.REALESRGAN,
        upscale_factor=2,
        enable_denoising=True,
        denoise_h=6,  # Gentle denoising for skin
        enable_contrast_enhancement=True,
        clahe_clip_limit=1.8,  # Very gentle contrast
        enable_gamma_correction=True,
        gamma_value=1.05,  # Minimal gamma
        enable_binarization=False,
        enable_background_cleaning=False,
        enable_bilateral_filter=True,
        bilateral_d=15,  # Larger bilateral filter for skin smoothing
        bilateral_sigma_color=80.0,
        bilateral_sigma_space=80.0,
    )

def _create_lossless_config():
    """Create lossless enhancement config"""
    return EnhancementConfig(
        document_type=DocumentType.PHOTO,
        upscale_method=UpscaleMethod.LANCZOS,  # Lossless upscaling
        upscale_factor=1,  # No upscaling
        enable_denoising=False,  # No denoising
        enable_contrast_enhancement=True,
        clahe_clip_limit=1.5,  # Minimal contrast
        enable_gamma_correction=False,  # No gamma
        enable_binarization=False,
        enable_background_cleaning=False,
        enable_bilateral_filter=False,  # No filtering
    )

def _create_comparison_grid(output_dir, original_image, enhanced_results):
    """Create a comparison grid of all results"""
    from ai_image_enhancer.utils.image_utils import create_image_grid
    
    # Collect all images
    images = [original_image]
    for result in enhanced_results:
        enhanced_image = load_image(result['output_path'])
        images.append(enhanced_image)
    
    # Create grid
    grid = create_image_grid(images, grid_size=(2, 3))
    
    # Save grid
    grid_output = os.path.join(output_dir, "comparison_grid.png")
    save_image(grid, grid_output)
    print(f"   ✅ Comparison grid saved: {grid_output}")

def _create_human_image_report(output_dir, image_path, original_quality, enhanced_results):
    """Create detailed report for human image enhancement"""
    
    report_path = os.path.join(output_dir, "human_image_enhancement_report.md")
    
    with open(report_path, 'w') as f:
        f.write("# 👨‍👩‍👧‍👦 Human Image Enhancement Report\n\n")
        f.write(f"**Input Image:** {image_path}\n")
        f.write(f"**Original Quality Score:** {original_quality:.1f}\n")
        f.write(f"**Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("## 📊 Enhancement Results\n\n")
        f.write("| Preset | Description | Quality Improvement | Processing Time |\n")
        f.write("|--------|-------------|-------------------|----------------|\n")
        
        for result in enhanced_results:
            f.write(f"| {result['preset']} | {result['description']} | {result['quality_improvement']:+.1f}% | {result['processing_time']:.2f}s |\n")
        
        f.write("\n## 🏆 Best Enhancement\n\n")
        best_result = max(enhanced_results, key=lambda x: x['quality_improvement'])
        f.write(f"**Best Preset:** {best_result['preset']}\n")
        f.write(f"**Improvement:** {best_result['quality_improvement']:+.1f}%\n")
        f.write(f"**Processing Time:** {best_result['processing_time']:.2f}s\n\n")
        
        f.write("## 📸 PNG Format Benefits\n\n")
        f.write("- ✅ Lossless compression preserves image quality\n")
        f.write("- ✅ Transparency support (if present)\n")
        f.write("- ✅ Better for high-quality human images\n")
        f.write("- ✅ No compression artifacts\n")
        f.write("- ✅ Excellent for portraits and detailed photos\n")
    
    print(f"   ✅ Report saved: {report_path}")

def main():
    """Main function with command line interface for multiple images"""
    parser = argparse.ArgumentParser(description="Test AI Image Enhancer with human images in PNG format")
    parser.add_argument("image_paths", nargs="+", help="Path(s) to PNG image file(s) or directory")
    parser.add_argument("--output-dir", default="human_image_test_results", help="Output directory")
    parser.add_argument("--test-png-features", action="store_true", help="Test PNG-specific features")
    parser.add_argument("--batch-dir", help="Directory for batch processing test")
    parser.add_argument("--preset", choices=["gentle", "portrait", "high_quality", "skin_friendly", "standard"], 
                       default="standard", help="Enhancement preset to use")
    
    args = parser.parse_args()
    
    print("🚀 AI IMAGE ENHANCER - HUMAN IMAGE TESTING")
    print("Specialized for PNG format human images")
    print("=" * 60)
    
    # Handle multiple images
    all_images = []
    for path in args.image_paths:
        if os.path.isdir(path):
            # Directory - find all PNG files
            png_files = list(Path(path).glob("*.png")) + list(Path(path).glob("*.PNG"))
            all_images.extend([str(f) for f in png_files])
        else:
            # Single file
            all_images.append(path)
    
    if not all_images:
        print("❌ No images found!")
        return
    
    print(f"📸 Found {len(all_images)} images to process")
    
    # Process each image
    successful_count = 0
    for i, image_path in enumerate(all_images, 1):
        print(f"\n{'='*60}")
        print(f"Processing image {i}/{len(all_images)}: {os.path.basename(image_path)}")
        print(f"{'='*60}")
        
        # Create individual output directory
        image_name = os.path.splitext(os.path.basename(image_path))[0]
        image_output_dir = os.path.join(args.output_dir, f"{image_name}_results")
        
        # Test single image enhancement
        if args.preset == "single":
            success = test_single_preset(image_path, image_output_dir, args.preset)
        else:
            success = test_human_image_enhancement(image_path, image_output_dir)
        
        if success:
            successful_count += 1
            
        # Test PNG-specific features
        if args.test_png_features:
            test_png_specific_features(image_path, os.path.join(image_output_dir, "png_features"))
    
    # Test batch processing if requested
    if args.batch_dir:
        test_human_image_batch(args.batch_dir, os.path.join(args.output_dir, "batch_results"))
    
    print(f"\n🎉 PROCESSING COMPLETE!")
    print(f"📊 Successfully processed: {successful_count}/{len(all_images)} images")
    print(f"📁 All results saved in: {args.output_dir}")
    
    if successful_count == len(all_images):
        print("✅ All images processed successfully!")
        print("The AI Image Enhancer works excellently with human images in PNG format!")
    else:
        print("⚠️  Some images failed. Check the error messages above.")

def test_single_preset(image_path, output_dir, preset_name):
    """Test with a single preset for quick testing"""
    
    print(f"🎨 QUICK TEST - {preset_name.upper()} PRESET")
    print("=" * 50)
    
    os.makedirs(output_dir, exist_ok=True)
    
    if not os.path.exists(image_path):
        print(f"❌ Image file not found: {image_path}")
        return False
    
    try:
        # Load image
        original_image = load_image(image_path)
        original_quality = calculate_image_quality_score(original_image)
        
        # Choose preset
        preset_configs = {
            "gentle": _create_gentle_photo_config(),
            "portrait": _create_portrait_config(),
            "high_quality": _create_high_quality_config(),
            "skin_friendly": _create_skin_friendly_config(),
            "standard": PresetConfigs.photo_standard()
        }
        
        config = preset_configs.get(preset_name, PresetConfigs.photo_standard())
        
        # Enhance
        enhancer = AIImageEnhancer(config)
        start_time = time.time()
        enhanced_image = enhancer.enhance_image(original_image)
        processing_time = time.time() - start_time
        
        # Calculate improvement
        enhanced_quality = calculate_image_quality_score(enhanced_image)
        improvement = ((enhanced_quality - original_quality) / original_quality) * 100
        
        # Save results
        original_output = os.path.join(output_dir, "original.png")
        enhanced_output = os.path.join(output_dir, f"enhanced_{preset_name}.png")
        
        save_image(original_image, original_output)
        save_image(enhanced_image, enhanced_output)
        
        print(f"📊 Quality: {original_quality:.1f} → {enhanced_quality:.1f} ({improvement:+.1f}%)")
        print(f"⏱️  Time: {processing_time:.2f}s")
        print(f"✅ Saved: {enhanced_output}")
        
        return True
        
    except Exception as e:
        print(f"❌ Enhancement failed: {e}")
        return False

# Simple test functions for direct use
def quick_test_single_image(image_path, output_dir="quick_test_results"):
    """Quick test function for a single image"""
    print(f"🚀 Quick testing: {image_path}")
    return test_single_preset(image_path, output_dir, "standard")

def quick_test_multiple_images(image_paths, output_dir="multi_test_results"):
    """Quick test function for multiple images"""
    print(f"🚀 Quick testing {len(image_paths)} images")
    
    os.makedirs(output_dir, exist_ok=True)
    successful = 0
    
    for i, image_path in enumerate(image_paths, 1):
        print(f"\n--- Image {i}/{len(image_paths)}: {os.path.basename(image_path)} ---")
        
        image_name = os.path.splitext(os.path.basename(image_path))[0]
        image_output_dir = os.path.join(output_dir, f"{image_name}_result")
        
        if quick_test_single_image(image_path, image_output_dir):
            successful += 1
    
    print(f"\n🎉 Results: {successful}/{len(image_paths)} images processed successfully")
    return successful == len(image_paths)

def test_with_your_images():
    """Example function to test with your images"""
    
    # Test with your human image
    test_images = [
        "/root/jeevan/human_1.png",
        # Add more image paths here as needed
    ]
    
    print("👨‍👩‍👧‍👦 TESTING WITH YOUR IMAGES")
    print("=" * 60)
    
    return quick_test_multiple_images(test_images, "your_image_results")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        main()
    else:
        print("🎯 AI IMAGE ENHANCER - HUMAN IMAGE TESTING")
        print("=" * 60)
        print("Usage options:")
        print("1. Command line: python test_human_images.py <image_path(s)>")
        print("2. Multiple images: python test_human_images.py image1.png image2.png image3.png")
        print("3. Directory: python test_human_images.py /path/to/image/directory/")
        print("4. Quick test: python test_human_images.py /root/jeevan/human_1.png")
        print("\nExample commands:")
        print("python test_human_images.py /root/jeevan/human_1.png")
        print("python test_human_images.py /root/jeevan/human_1.png --preset gentle")
        print("python test_human_images.py /root/jeevan/human_1.png --test-png-features")
        print("\n" + "="*60)
        
        # Automatically test with your image if no arguments provided
        print("🚀 Running automatic test with your image...")
        test_with_your_images() 