#!/usr/bin/env python3
"""
🎨 COLOR IMAGE ENHANCEMENT TEST SCRIPT
Test script for color images with important notes about grayscale conversion.

⚠️  IMPORTANT: This library converts color images to grayscale for processing.
This is because it was designed primarily for document enhancement.

HOW TO USE:
1. Change the IMAGE_PATH to your color image
2. Run: python test_color_images.py
3. Check the results in the output folder

SUPPORTED FORMATS: JPG, PNG, BMP, TIFF, WebP
"""

import os
import sys
import time
from pathlib import Path

# Add the library to path (adjust if needed)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from ai_image_enhancer import AIImageEnhancer, PresetConfigs
from ai_image_enhancer.utils.image_utils import load_image, save_image, calculate_image_quality_score

# ==========================================
# 🎯 CHANGE THIS PATH TO YOUR IMAGE
# ==========================================
IMAGE_PATH = "/path/to/your/color_image.png"  # Change this to your image path
OUTPUT_DIR = "color_image_results"

# ==========================================
# 📋 AVAILABLE PRESETS FOR COLOR IMAGES
# ==========================================
PRESETS = {
    "gentle": {
        "config": PresetConfigs.gentle_enhancement(),
        "description": "😊 Gentle enhancement (best for natural colors)",
        "best_for": "Natural photos, portraits"
    },
    "standard": {
        "config": PresetConfigs.standard_enhancement(),
        "description": "⚡ Standard enhancement",
        "best_for": "General purpose images"
    },
    "vivid": {
        "config": PresetConfigs.vivid_enhancement(),
        "description": "🌈 Vivid enhancement",
        "best_for": "Photos needing contrast boost"
    },
    "natural": {
        "config": PresetConfigs.natural_enhancement(),
        "description": "🌿 Natural enhancement",
        "best_for": "Landscapes, nature photos"
    },
    "high_quality": {
        "config": PresetConfigs.high_quality_enhancement(),
        "description": "💎 High-quality enhancement",
        "best_for": "Professional photography"
    }
}

def test_color_images():
    """Test color image enhancement (with grayscale conversion warning)"""
    
    print("🎨 COLOR IMAGE ENHANCEMENT TEST")
    print("=" * 60)
    print(f"📁 Input: {IMAGE_PATH}")
    print(f"📁 Output: {OUTPUT_DIR}")
    print("⚠️  WARNING: This library converts color images to grayscale!")
    print("   This is because it was designed for document enhancement.")
    print("=" * 60)
    
    # Check if image exists
    if not os.path.exists(IMAGE_PATH):
        print(f"❌ Image not found: {IMAGE_PATH}")
        print("💡 Please change IMAGE_PATH in the script to your image file")
        return False
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    try:
        # Load and analyze original
        print("🔍 Loading and analyzing color image...")
        original_image = load_image(IMAGE_PATH)
        original_quality = calculate_image_quality_score(original_image)
        
        print(f"📊 Original quality score: {original_quality:.1f}")
        print(f"📐 Image dimensions: {original_image.shape}")
        
        # Check if color image
        if len(original_image.shape) == 3 and original_image.shape[2] == 3:
            print("🎨 Color image detected - will be converted to grayscale")
            print("⚠️  Original colors will be lost in the enhanced version")
        else:
            print("⚫ Grayscale image detected")
        
        # Save original
        original_output = os.path.join(OUTPUT_DIR, "1_original.png")
        save_image(original_image, original_output)
        print(f"✅ Original saved: {original_output}")
        
        # Test each preset
        results = []
        
        for preset_name, preset_info in PRESETS.items():
            print(f"\n🎛️  Testing {preset_name} preset...")
            print(f"   {preset_info['description']}")
            print(f"   Best for: {preset_info['best_for']}")
            
            # Create enhancer
            enhancer = AIImageEnhancer(preset_info['config'])
            
            # Enhance image
            start_time = time.time()
            enhanced_image = enhancer.enhance_image(original_image)
            processing_time = time.time() - start_time
            
            # Calculate improvement
            enhanced_quality = calculate_image_quality_score(enhanced_image)
            improvement = ((enhanced_quality - original_quality) / original_quality) * 100
            
            # Save result
            output_path = os.path.join(OUTPUT_DIR, f"2_enhanced_{preset_name}.png")
            save_image(enhanced_image, output_path)
            
            results.append({
                'preset': preset_name,
                'improvement': improvement,
                'time': processing_time,
                'description': preset_info['description'],
                'output': output_path
            })
            
            print(f"   📊 {original_quality:.1f} → {enhanced_quality:.1f} ({improvement:+.1f}%)")
            print(f"   ⏱️  {processing_time:.2f}s")
            print(f"   ✅ Saved: {output_path}")
        
        # Show results summary
        print(f"\n🏆 RESULTS SUMMARY")
        print("=" * 60)
        
        # Sort by improvement
        sorted_results = sorted(results, key=lambda x: x['improvement'], reverse=True)
        
        for i, result in enumerate(sorted_results, 1):
            medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else f"{i}."
            print(f"{medal} {result['preset']}: {result['improvement']:+.1f}% improvement")
        
        best_result = sorted_results[0]
        print(f"\n🎉 Best result: {best_result['preset']} with {best_result['improvement']:+.1f}% improvement")
        print(f"📁 All results saved in: {OUTPUT_DIR}")
        
        # Color conversion warning
        print("\n⚠️  COLOR CONVERSION WARNING:")
        print("All enhanced images are grayscale because the library")
        print("converts color images to grayscale for processing.")
        print("This is designed for document enhancement, not photos.")
        
        # Create summary report
        create_summary_report(results, sorted_results[0])
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def quick_test():
    """Quick test with the gentle preset (recommended for color images)"""
    
    print("🚀 QUICK COLOR IMAGE TEST")
    print("Using gentle preset (recommended for color images)")
    print("⚠️  WARNING: Output will be grayscale!")
    print("=" * 50)
    
    if not os.path.exists(IMAGE_PATH):
        print(f"❌ Image not found: {IMAGE_PATH}")
        print("💡 Please change IMAGE_PATH in the script to your image file")
        return False
    
    try:
        # Use gentle preset
        enhancer = AIImageEnhancer(PresetConfigs.gentle_enhancement())
        
        print("🔄 Enhancing color image...")
        start_time = time.time()
        enhanced_image = enhancer.enhance_image_from_path(IMAGE_PATH)
        processing_time = time.time() - start_time
        
        # Save result
        output_path = "quick_enhanced_color.png"
        enhancer.save_enhanced_image(enhanced_image, output_path)
        
        print(f"✅ Enhanced image saved: {output_path}")
        print(f"⏱️  Processing time: {processing_time:.2f}s")
        print("⚠️  Note: Output is grayscale, not color")
        print("🎉 Color image enhancement complete!")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def create_summary_report(results, best_result):
    """Create a summary report of the enhancement results"""
    
    report_path = os.path.join(OUTPUT_DIR, "enhancement_report.txt")
    
    with open(report_path, 'w') as f:
        f.write("🎨 COLOR IMAGE ENHANCEMENT REPORT\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Input Image: {IMAGE_PATH}\n")
        f.write(f"Test Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("IMPORTANT WARNING:\n")
        f.write("This library converts color images to grayscale for processing.\n")
        f.write("All enhanced images will be grayscale, not color.\n")
        f.write("This is designed for document enhancement, not photo enhancement.\n\n")
        
        f.write("PRESET RESULTS:\n")
        f.write("-" * 30 + "\n")
        
        for result in sorted(results, key=lambda x: x['improvement'], reverse=True):
            f.write(f"{result['preset']}: {result['improvement']:+.1f}% improvement\n")
            f.write(f"  {result['description']}\n")
            f.write(f"  Processing time: {result['time']:.2f}s\n")
            f.write(f"  Output: {result['output']}\n\n")
        
        f.write(f"BEST RESULT: {best_result['preset']} with {best_result['improvement']:+.1f}% improvement\n")
        f.write("\nRECOMMENDATIONS:\n")
        f.write("- Use 'gentle' preset for most natural-looking results\n")
        f.write("- Use 'standard' preset for general-purpose enhancement\n")
        f.write("- Use 'vivid' preset for high-contrast images\n")
        f.write("- Use 'natural' preset for landscape/nature photos\n")
        f.write("\nLIMITATIONS:\n")
        f.write("- Color information is lost during processing\n")
        f.write("- Library is optimized for document enhancement\n")
        f.write("- For true color photo enhancement, use specialized tools\n")
    
    print(f"📋 Report saved: {report_path}")

def analyze_color_image():
    """Analyze the color image properties"""
    
    print("🔍 COLOR IMAGE ANALYSIS")
    print("=" * 35)
    
    if not os.path.exists(IMAGE_PATH):
        print(f"❌ Image not found: {IMAGE_PATH}")
        return False
    
    try:
        image = load_image(IMAGE_PATH)
        quality = calculate_image_quality_score(image)
        
        print(f"📁 File: {IMAGE_PATH}")
        print(f"📐 Dimensions: {image.shape}")
        print(f"📊 Quality Score: {quality:.1f}")
        
        if len(image.shape) == 3:
            print(f"🎨 Color Channels: {image.shape[2]}")
            print("⚠️  Will be converted to grayscale")
            
            # Basic color analysis
            import numpy as np
            avg_r = np.mean(image[:,:,0])
            avg_g = np.mean(image[:,:,1])
            avg_b = np.mean(image[:,:,2])
            
            print(f"🔴 Average Red: {avg_r:.1f}")
            print(f"🟢 Average Green: {avg_g:.1f}")
            print(f"🔵 Average Blue: {avg_b:.1f}")
            
            # Dominant color
            dominant_channel = np.argmax([avg_r, avg_g, avg_b])
            colors = ['Red', 'Green', 'Blue']
            print(f"🎯 Dominant color: {colors[dominant_channel]}")
            
        else:
            print("⚫ Already grayscale")
        
        # File size
        file_size = os.path.getsize(IMAGE_PATH)
        print(f"💾 File Size: {file_size / (1024*1024):.2f} MB")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def show_color_conversion_info():
    """Show information about color conversion"""
    
    print("🎨 COLOR CONVERSION INFORMATION")
    print("=" * 40)
    print()
    print("❓ WHY DOES THIS LIBRARY CONVERT TO GRAYSCALE?")
    print("This library was designed primarily for document enhancement,")
    print("where color is usually not important. The focus is on:")
    print("- Text clarity")
    print("- Noise reduction")
    print("- Background cleaning")
    print("- OCR optimization")
    print()
    print("🔄 WHAT HAPPENS TO COLOR IMAGES?")
    print("1. Color image is loaded")
    print("2. Converted to grayscale automatically")
    print("3. Enhancement algorithms are applied")
    print("4. Result is saved as grayscale")
    print()
    print("💡 ALTERNATIVES FOR COLOR PHOTOS:")
    print("- Use specialized photo enhancement tools")
    print("- Use AI photo enhancers designed for color images")
    print("- Use traditional photo editing software")
    print()
    print("✅ BEST USE CASES FOR THIS LIBRARY:")
    print("- Scanned documents")
    print("- Receipts and invoices")
    print("- Handwritten notes")
    print("- Forms and contracts")
    print("- PDFs and text documents")

def main():
    """Main function with user choice"""
    
    print("🎯 COLOR IMAGE ENHANCEMENT TOOL")
    print("Choose your test type:")
    print("1. Full test - Test all presets")
    print("2. Quick test - Test gentle preset only")
    print("3. Show preset information")
    print("4. Analyze color image properties")
    print("5. Show color conversion info")
    
    choice = input("\nEnter your choice (1/2/3/4/5): ").strip()
    
    if choice == "2":
        quick_test()
    elif choice == "3":
        print("\n📋 AVAILABLE PRESETS:")
        for name, info in PRESETS.items():
            print(f"\n{name.upper()}:")
            print(f"  {info['description']}")
            print(f"  Best for: {info['best_for']}")
    elif choice == "4":
        analyze_color_image()
    elif choice == "5":
        show_color_conversion_info()
    else:
        test_color_images()

if __name__ == "__main__":
    main() 