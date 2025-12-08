#!/usr/bin/env python3
"""
🖼️ IMAGE FILE TESTING SCRIPT
Test the world-class AI Image Enhancement Library with regular image files
(PNG, JPG, TIFF, BMP, etc.)
"""

import os
import sys
import time
import argparse
from pathlib import Path

# Add the library to path
sys.path.insert(0, '/root/jeevan/ai-image-enhancer')

from ai_image_enhancer.core.enhancer import AIImageEnhancer, PresetConfigs
from ai_image_enhancer.utils.image_utils import load_image, save_image, calculate_image_quality_score
import cv2
import numpy as np

def test_image_enhancement(image_path, output_dir="image_test_results", preset_name="intelligent", document_type="scanned"):
    """Test image enhancement with proper file handling"""
    
    print("🖼️ IMAGE FILE ENHANCEMENT TEST")
    print("=" * 50)
    print(f"📁 Input Image: {image_path}")
    print(f"📁 Output Directory: {output_dir}")
    print(f"🎛️ Preset: {preset_name}")
    print(f"📝 Document Type: {document_type}")
    print("=" * 50)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"❌ Image file not found: {image_path}")
        return False
    
    try:
        # Load and analyze original image
        print("🔍 Step 1: Loading image...")
        original_image = load_image(image_path)
        original_quality = calculate_image_quality_score(original_image)
        
        print(f"   📊 Original Quality Score: {original_quality:.1f}")
        print(f"   📐 Image Dimensions: {original_image.shape}")
        print(f"   🎨 Color Mode: {'Grayscale' if len(original_image.shape) == 2 else 'RGB'}")
        
        # Save original as both PNG and JPEG
        original_png = os.path.join(output_dir, "1_original.png")
        original_jpg = os.path.join(output_dir, "1_original.jpg")
        
        # Save with proper error handling
        _save_image_safely(original_image, original_png)
        _save_image_safely(original_image, original_jpg)
        
        print(f"   ✅ Original saved as PNG: {original_png}")
        print(f"   ✅ Original saved as JPG: {original_jpg}")
        
        # Get preset configuration
        print(f"\n🎛️ Step 2: Setting up {preset_name} preset...")
        config = _get_preset_config(preset_name, document_type)
        if not config:
            return False
        
        # Create enhancer
        enhancer = AIImageEnhancer(config)
        
        # Enhance the image
        print("🚀 Step 3: Enhancing image...")
        start_time = time.time()
        enhanced_image = enhancer.enhance_image(original_image)
        processing_time = time.time() - start_time
        
        # Calculate enhanced quality
        enhanced_quality = calculate_image_quality_score(enhanced_image)
        improvement = ((enhanced_quality - original_quality) / original_quality) * 100
        
        print(f"   📊 Enhanced Quality Score: {enhanced_quality:.1f}")
        print(f"   📈 Quality Improvement: {improvement:+.1f}%")
        print(f"   ⏱️ Processing Time: {processing_time:.2f}s")
        
        # Save enhanced image as both PNG and JPEG
        enhanced_png = os.path.join(output_dir, f"2_enhanced_{preset_name}.png")
        enhanced_jpg = os.path.join(output_dir, f"2_enhanced_{preset_name}.jpg")
        
        _save_image_safely(enhanced_image, enhanced_png)
        _save_image_safely(enhanced_image, enhanced_jpg)
        
        print(f"   ✅ Enhanced saved as PNG: {enhanced_png}")
        print(f"   ✅ Enhanced saved as JPG: {enhanced_jpg}")
        
        # Create summary report
        _create_summary_report(output_dir, image_path, preset_name, document_type,
                             original_quality, enhanced_quality, improvement, processing_time)
        
        print("\n🎉 IMAGE ENHANCEMENT COMPLETE!")
        print("=" * 50)
        print(f"📈 Quality improved by {improvement:+.1f}%")
        print(f"⚡ Processed in {processing_time:.2f} seconds")
        print(f"📁 All files saved in: {output_dir}")
        print("📥 Download the .jpg files for better compatibility!")
        
        return True
        
    except Exception as e:
        print(f"❌ Enhancement failed: {e}")
        return False

def test_batch_images(input_dir, output_dir="batch_test_results", preset_name="intelligent"):
    """Test batch enhancement of multiple images"""
    
    print("📁 BATCH IMAGE ENHANCEMENT TEST")
    print("=" * 50)
    
    # Supported image extensions
    supported_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp']
    
    # Find all images in directory
    image_files = []
    for ext in supported_extensions:
        image_files.extend(Path(input_dir).glob(f"*{ext}"))
        image_files.extend(Path(input_dir).glob(f"*{ext.upper()}"))
    
    if not image_files:
        print(f"❌ No supported image files found in: {input_dir}")
        print(f"Supported formats: {', '.join(supported_extensions)}")
        return
    
    print(f"📸 Found {len(image_files)} images to process")
    
    os.makedirs(output_dir, exist_ok=True)
    
    results = []
    
    for i, image_path in enumerate(image_files, 1):
        print(f"\n📷 Processing {i}/{len(image_files)}: {image_path.name}")
        
        try:
            # Load original
            original_image = load_image(str(image_path))
            original_quality = calculate_image_quality_score(original_image)
            
            # Create enhancer
            config = _get_preset_config(preset_name, "scanned")
            enhancer = AIImageEnhancer(config)
            
            # Enhance
            start_time = time.time()
            enhanced_image = enhancer.enhance_image(original_image)
            processing_time = time.time() - start_time
            
            enhanced_quality = calculate_image_quality_score(enhanced_image)
            improvement = ((enhanced_quality - original_quality) / original_quality) * 100
            
            # Save results
            base_name = image_path.stem
            original_output = os.path.join(output_dir, f"{base_name}_original.jpg")
            enhanced_output = os.path.join(output_dir, f"{base_name}_enhanced.jpg")
            
            _save_image_safely(original_image, original_output)
            _save_image_safely(enhanced_image, enhanced_output)
            
            results.append({
                'name': image_path.name,
                'original_quality': original_quality,
                'enhanced_quality': enhanced_quality,
                'improvement': improvement,
                'time': processing_time
            })
            
            print(f"   📊 {original_quality:.1f} → {enhanced_quality:.1f} ({improvement:+.1f}%) in {processing_time:.2f}s")
            
        except Exception as e:
            print(f"   ❌ Failed: {e}")
    
    # Summary
    if results:
        print(f"\n🏆 BATCH PROCESSING SUMMARY")
        print("=" * 60)
        
        avg_improvement = sum(r['improvement'] for r in results) / len(results)
        avg_time = sum(r['time'] for r in results) / len(results)
        
        print(f"📸 Images processed: {len(results)}")
        print(f"📈 Average improvement: {avg_improvement:+.1f}%")
        print(f"⏱️ Average time per image: {avg_time:.2f}s")
        print(f"🎯 Best improvement: {max(results, key=lambda x: x['improvement'])['improvement']:+.1f}%")
        
        # Save batch report
        _create_batch_report(output_dir, results, preset_name)

def test_different_document_types(image_path, output_dir="document_type_test"):
    """Test the same image with different document type presets"""
    
    print("📝 DOCUMENT TYPE COMPARISON")
    print("=" * 50)
    
    document_presets = [
        ("scanned_intelligent", "Scanned document - intelligent"),
        ("scanned_text_clarity", "Scanned document - text clarity"),
        ("scanned_edge_preserving", "Scanned document - edge preserving"),
        ("photo_standard", "Photo - standard enhancement")
    ]
    
    os.makedirs(output_dir, exist_ok=True)
    results = []
    
    # Load original once
    try:
        original_image = load_image(image_path)
        original_quality = calculate_image_quality_score(original_image)
        
        # Save original
        _save_image_safely(original_image, os.path.join(output_dir, "0_original.jpg"))
        
    except Exception as e:
        print(f"❌ Failed to load image: {e}")
        return
    
    # Test each preset
    for preset_name, description in document_presets:
        print(f"\n🧪 Testing: {preset_name.upper()}")
        print(f"   📝 {description}")
        
        try:
            # Get appropriate preset
            if preset_name.startswith("scanned_"):
                preset_func_name = preset_name.replace("scanned_", "scanned_document_")
                config = getattr(PresetConfigs, preset_func_name)()
            else:
                config = getattr(PresetConfigs, preset_name)()
            
            enhancer = AIImageEnhancer(config)
            
            start_time = time.time()
            enhanced = enhancer.enhance_image(original_image)
            processing_time = time.time() - start_time
            
            enhanced_quality = calculate_image_quality_score(enhanced)
            improvement = ((enhanced_quality - original_quality) / original_quality) * 100
            
            # Save result
            output_path = os.path.join(output_dir, f"{preset_name}_enhanced.jpg")
            _save_image_safely(enhanced, output_path)
            
            results.append({
                'name': preset_name,
                'description': description,
                'quality': enhanced_quality,
                'improvement': improvement,
                'time': processing_time
            })
            
            print(f"   📊 Quality: {enhanced_quality:.1f} ({improvement:+.1f}%)")
            print(f"   ⏱️ Time: {processing_time:.2f}s")
            
        except Exception as e:
            print(f"   ❌ Failed: {e}")
    
    # Summary
    if results:
        print(f"\n🏆 DOCUMENT TYPE COMPARISON")
        print("=" * 60)
        results.sort(key=lambda x: x['improvement'], reverse=True)
        
        print(f"{'Preset':<25} {'Quality':<8} {'Improvement':<12} {'Time':<6}")
        print("-" * 60)
        for r in results:
            print(f"{r['name']:<25} {r['quality']:<8.1f} {r['improvement']:+.1f}% {r['time']:<6.2f}s")
        
        best = results[0]
        print(f"\n🥇 BEST: {best['name']} ({best['improvement']:+.1f}% improvement)")

def _get_preset_config(preset_name, document_type="scanned"):
    """Get preset configuration by name and document type"""
    scanned_presets = {
        "intelligent": PresetConfigs.scanned_document_intelligent,
        "text_clarity": PresetConfigs.scanned_document_text_clarity,
        "edge_preserving": PresetConfigs.scanned_document_edge_preserving,
        "noise_reduction": PresetConfigs.scanned_document_noise_reduction,
        "minimal": PresetConfigs.scanned_document_minimal,
        "aggressive": PresetConfigs.scanned_document_aggressive,
        "clean": PresetConfigs.scanned_document_clean,
        "ocr_optimized": PresetConfigs.scanned_document_ocr_optimized
    }
    
    photo_presets = {
        "standard": PresetConfigs.photo_standard
    }
    
    if document_type == "scanned":
        presets = scanned_presets
    else:
        presets = photo_presets
    
    if preset_name in presets:
        return presets[preset_name]()
    else:
        print(f"❌ Unknown preset: {preset_name}")
        print(f"Available presets for {document_type}: {', '.join(presets.keys())}")
        return None

def _save_image_safely(image, output_path):
    """Save image with proper error handling and format conversion"""
    try:
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Convert image if needed
        if len(image.shape) == 2:
            # Grayscale
            from PIL import Image
            pil_image = Image.fromarray(image, mode='L')
        else:
            # RGB
            from PIL import Image
            pil_image = Image.fromarray(image)
        
        # Save with appropriate quality
        if output_path.lower().endswith(('.jpg', '.jpeg')):
            pil_image.save(output_path, 'JPEG', quality=95, optimize=True)
        else:
            pil_image.save(output_path, 'PNG', optimize=True)
        
        # Verify file was created and has size > 0
        if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
            return True
        else:
            raise Exception("File was not created properly")
            
    except Exception as e:
        print(f"❌ Failed to save {output_path}: {e}")
        return False

def _create_summary_report(output_dir, image_path, preset_name, document_type, original_quality, enhanced_quality, improvement, processing_time):
    """Create a text summary report"""
    report_path = os.path.join(output_dir, "enhancement_report.txt")
    
    try:
        with open(report_path, 'w') as f:
            f.write("🖼️ IMAGE ENHANCEMENT REPORT\n")
            f.write("=" * 40 + "\n\n")
            f.write(f"Input Image: {image_path}\n")
            f.write(f"Preset Used: {preset_name}\n")
            f.write(f"Document Type: {document_type}\n")
            f.write(f"Processing Time: {processing_time:.2f} seconds\n\n")
            f.write("QUALITY METRICS:\n")
            f.write(f"- Original Quality: {original_quality:.1f}\n")
            f.write(f"- Enhanced Quality: {enhanced_quality:.1f}\n")
            f.write(f"- Improvement: {improvement:+.1f}%\n\n")
            f.write("FILES CREATED:\n")
            f.write("- 1_original.jpg (original image)\n")
            f.write("- 1_original.png (original image)\n")
            f.write(f"- 2_enhanced_{preset_name}.jpg (enhanced result)\n")
            f.write(f"- 2_enhanced_{preset_name}.png (enhanced result)\n\n")
            f.write("RECOMMENDATION:\n")
            if improvement > 20:
                f.write("✅ Excellent improvement! Ready for production use.\n")
            elif improvement > 10:
                f.write("✅ Good improvement. Suitable for most use cases.\n")
            elif improvement > 0:
                f.write("⚠️ Moderate improvement. Consider different preset.\n")
            else:
                f.write("❌ No improvement. Original may be better quality.\n")
        
        print(f"   📋 Report saved: {report_path}")
        
    except Exception as e:
        print(f"❌ Failed to create report: {e}")

def _create_batch_report(output_dir, results, preset_name):
    """Create a batch processing report"""
    report_path = os.path.join(output_dir, "batch_report.txt")
    
    try:
        with open(report_path, 'w') as f:
            f.write("📁 BATCH ENHANCEMENT REPORT\n")
            f.write("=" * 40 + "\n\n")
            f.write(f"Preset Used: {preset_name}\n")
            f.write(f"Images Processed: {len(results)}\n\n")
            
            f.write("INDIVIDUAL RESULTS:\n")
            f.write("-" * 60 + "\n")
            for r in results:
                f.write(f"{r['name']:<30} {r['original_quality']:>6.1f} → {r['enhanced_quality']:>6.1f} ({r['improvement']:+6.1f}%) {r['time']:>6.2f}s\n")
            
            f.write("\nSUMMARY STATISTICS:\n")
            avg_improvement = sum(r['improvement'] for r in results) / len(results)
            avg_time = sum(r['time'] for r in results) / len(results)
            best_improvement = max(r['improvement'] for r in results)
            worst_improvement = min(r['improvement'] for r in results)
            
            f.write(f"- Average Improvement: {avg_improvement:+.1f}%\n")
            f.write(f"- Best Improvement: {best_improvement:+.1f}%\n")
            f.write(f"- Worst Improvement: {worst_improvement:+.1f}%\n")
            f.write(f"- Average Processing Time: {avg_time:.2f}s\n")
        
        print(f"📋 Batch report saved: {report_path}")
        
    except Exception as e:
        print(f"❌ Failed to create batch report: {e}")

def main():
    """Main function with command line interface"""
    parser = argparse.ArgumentParser(description="Test image file enhancement")
    parser.add_argument("image_path", help="Path to image file to enhance")
    parser.add_argument("--preset", default="intelligent", 
                       choices=["intelligent", "text_clarity", "edge_preserving", "noise_reduction", "minimal", "aggressive", "clean", "ocr_optimized", "standard"],
                       help="Enhancement preset to use")
    parser.add_argument("--output", default="image_test_results", help="Output directory")
    parser.add_argument("--document-type", default="scanned", choices=["scanned", "photo"], help="Document type")
    parser.add_argument("--batch", action="store_true", help="Process all images in directory")
    parser.add_argument("--compare-types", action="store_true", help="Compare different document types")
    
    args = parser.parse_args()
    
    print("🌟 AI IMAGE ENHANCEMENT LIBRARY - IMAGE TESTER")
    print("=" * 60)
    
    if args.batch:
        test_batch_images(args.image_path, args.output, args.preset)
    elif args.compare_types:
        test_different_document_types(args.image_path, args.output)
    else:
        test_image_enhancement(args.image_path, args.output, args.preset, args.document_type)

if __name__ == "__main__":
    # Default test if no arguments
    if len(sys.argv) == 1:
        # Run default test with the specified image
        print("🌟 AI IMAGE ENHANCEMENT LIBRARY - IMAGE TESTER")
        print("=" * 60)
        print("🖼️ Running default test with: /root/jeevan/ai_enhancer_testing/testing_1.jpeg")
        
        test_image_enhancement(
            image_path="/root/jeevan/ai_enhancer_testing/testing_2.jpg",
            output_dir="image_test_results",
            preset_name="intelligent",
            document_type="scanned"
        )
    else:
        main() 