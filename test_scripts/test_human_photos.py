#!/usr/bin/env python3
"""
👤 HUMAN PHOTO ENHANCEMENT TEST SCRIPT
Easy-to-use test script for enhancing human photos, portraits, and people images.

HOW TO USE:
1. Change the IMAGE_PATH to your human photo
2. Run: python test_human_photos.py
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
IMAGE_PATH = "/path/to/your/human_photo.png"  # Change this to your image path
OUTPUT_DIR = "human_photo_results"

# ==========================================
# 📋 AVAILABLE PRESETS FOR HUMAN PHOTOS
# ==========================================
PRESETS = {
    "gentle": {
        "config": PresetConfigs.gentle_enhancement(),
        "description": "😊 Gentle enhancement preserving natural skin tones",
        "best_for": "Natural-looking portraits, family photos"
    },
    "portrait": {
        "config": PresetConfigs.portrait_enhancement(),
        "description": "👨 Portrait-focused enhancement",
        "best_for": "Professional portraits, headshots"
    },
    "skin_friendly": {
        "config": PresetConfigs.skin_friendly_enhancement(),
        "description": "🌟 Skin-preserving enhancement",
        "best_for": "Close-up portraits, skin texture preservation"
    },
    "standard": {
        "config": PresetConfigs.standard_enhancement(),
        "description": "⚡ Standard enhancement",
        "best_for": "General purpose, good sharpness"
    },
    "high_quality": {
        "config": PresetConfigs.high_quality_enhancement(),
        "description": "💎 High-quality enhancement",
        "best_for": "Professional photography, fine details"
    }
}

def test_human_photos():
    """Test human photo enhancement with different presets"""
    
    print("👤 HUMAN PHOTO ENHANCEMENT TEST")
    print("=" * 60)
    print(f"📁 Input: {IMAGE_PATH}")
    print(f"📁 Output: {OUTPUT_DIR}")
    print("⚠️  Note: This library converts color images to grayscale")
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
        print("🔍 Loading and analyzing photo...")
        original_image = load_image(IMAGE_PATH)
        original_quality = calculate_image_quality_score(original_image)
        
        print(f"📊 Original quality score: {original_quality:.1f}")
        print(f"📐 Image dimensions: {original_image.shape}")
        
        # Check if color image
        if len(original_image.shape) == 3 and original_image.shape[2] == 3:
            print("🎨 Color image detected - will be converted to grayscale")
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
            
            # Enhance photo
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
        
        # Visual quality note
        print("\n📝 VISUAL QUALITY NOTE:")
        print("The 'gentle' preset often looks most natural for human photos")
        print("even if it doesn't have the highest numerical score.")
        
        # Create summary report
        create_summary_report(results, sorted_results[0])
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def quick_test():
    """Quick test with the gentle preset (recommended for most human photos)"""
    
    print("🚀 QUICK HUMAN PHOTO TEST")
    print("Using gentle preset (recommended for most human photos)")
    print("=" * 50)
    
    if not os.path.exists(IMAGE_PATH):
        print(f"❌ Image not found: {IMAGE_PATH}")
        print("💡 Please change IMAGE_PATH in the script to your image file")
        return False
    
    try:
        # Use gentle preset
        enhancer = AIImageEnhancer(PresetConfigs.gentle_enhancement())
        
        print("🔄 Enhancing photo...")
        start_time = time.time()
        enhanced_image = enhancer.enhance_image_from_path(IMAGE_PATH)
        processing_time = time.time() - start_time
        
        # Save result
        output_path = "quick_enhanced_photo.png"
        enhancer.save_enhanced_image(enhanced_image, output_path)
        
        print(f"✅ Enhanced photo saved: {output_path}")
        print(f"⏱️  Processing time: {processing_time:.2f}s")
        print("🎉 Photo enhancement complete!")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def create_summary_report(results, best_result):
    """Create a summary report of the enhancement results"""
    
    report_path = os.path.join(OUTPUT_DIR, "enhancement_report.txt")
    
    with open(report_path, 'w') as f:
        f.write("👤 HUMAN PHOTO ENHANCEMENT REPORT\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Input Image: {IMAGE_PATH}\n")
        f.write(f"Test Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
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
        f.write("- Use 'portrait' preset for professional headshots\n")
        f.write("- Use 'skin_friendly' preset for close-up portraits\n")
        f.write("- Use 'standard' preset for general-purpose enhancement\n")
        f.write("\nIMPORTANT NOTE:\n")
        f.write("This library converts color images to grayscale for processing.\n")
        f.write("The 'gentle' preset often provides the most natural visual results.\n")
    
    print(f"📋 Report saved: {report_path}")

def analyze_image_properties():
    """Analyze the input image properties"""
    
    print("🔍 IMAGE ANALYSIS")
    print("=" * 30)
    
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
        else:
            print("⚫ Already grayscale")
        
        # File size
        file_size = os.path.getsize(IMAGE_PATH)
        print(f"💾 File Size: {file_size / (1024*1024):.2f} MB")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def main():
    """Main function with user choice"""
    
    print("🎯 HUMAN PHOTO ENHANCEMENT TOOL")
    print("Choose your test type:")
    print("1. Full test - Test all presets (recommended)")
    print("2. Quick test - Test gentle preset only")
    print("3. Show preset information")
    print("4. Analyze image properties")
    
    choice = input("\nEnter your choice (1/2/3/4): ").strip()
    
    if choice == "2":
        quick_test()
    elif choice == "3":
        print("\n📋 AVAILABLE PRESETS:")
        for name, info in PRESETS.items():
            print(f"\n{name.upper()}:")
            print(f"  {info['description']}")
            print(f"  Best for: {info['best_for']}")
    elif choice == "4":
        analyze_image_properties()
    else:
        test_human_photos()

if __name__ == "__main__":
    main() 