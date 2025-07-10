#!/usr/bin/env python3
"""
🎯 GENERAL PURPOSE IMAGE ENHANCEMENT TEST SCRIPT
Comprehensive test script demonstrating all library capabilities and features.

This script shows:
- Multiple image formats (JPG, PNG, PDF, TIFF, BMP, WebP)
- Various enhancement presets and their use cases
- Quality scoring and comparison
- Performance benchmarking
- Batch processing capabilities

HOW TO USE:
1. Change the IMAGE_PATH to your image file
2. Run: python test_general_purpose.py
3. Check the results in the output folder

SUPPORTED FORMATS: JPG, PNG, PDF, TIFF, BMP, WebP
"""

import os
import sys
import time
from pathlib import Path
import numpy as np

# Add the library to path (adjust if needed)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from ai_image_enhancer import AIImageEnhancer, PresetConfigs, EnhancementConfig
from ai_image_enhancer.utils.image_utils import load_image, save_image, calculate_image_quality_score

# ==========================================
# 🎯 CHANGE THIS PATH TO YOUR IMAGE
# ==========================================
IMAGE_PATH = "/path/to/your/image.png"  # Change this to your image path
OUTPUT_DIR = "general_purpose_results"

# ==========================================
# 📋 ALL AVAILABLE PRESETS
# ==========================================
PRESETS = {
    # General Enhancement
    "gentle": {
        "config": PresetConfigs.gentle_enhancement(),
        "description": "😊 Gentle enhancement preserving natural appearance",
        "category": "General",
        "best_for": "Natural photos, portraits"
    },
    "standard": {
        "config": PresetConfigs.standard_enhancement(),
        "description": "⚡ Standard enhancement with balanced settings",
        "category": "General",
        "best_for": "General purpose images"
    },
    "high_quality": {
        "config": PresetConfigs.high_quality_enhancement(),
        "description": "💎 High-quality enhancement with fine details",
        "category": "General",
        "best_for": "Professional photography"
    },
    "vivid": {
        "config": PresetConfigs.vivid_enhancement(),
        "description": "🌈 Vivid enhancement with contrast boost",
        "category": "General",
        "best_for": "Photos needing contrast"
    },
    "natural": {
        "config": PresetConfigs.natural_enhancement(),
        "description": "🌿 Natural enhancement preserving realism",
        "category": "General",
        "best_for": "Landscapes, nature photos"
    },
    
    # Portrait Enhancement
    "portrait": {
        "config": PresetConfigs.portrait_enhancement(),
        "description": "👨 Portrait-focused enhancement",
        "category": "Portrait",
        "best_for": "Professional portraits, headshots"
    },
    "skin_friendly": {
        "config": PresetConfigs.skin_friendly_enhancement(),
        "description": "🌟 Skin-preserving enhancement",
        "category": "Portrait",
        "best_for": "Close-up portraits"
    },
    
    # Document Enhancement
    "doc_intelligent": {
        "config": PresetConfigs.scanned_document_intelligent(),
        "description": "🧠 Intelligent document enhancement",
        "category": "Document",
        "best_for": "General scanned documents"
    },
    "doc_clean": {
        "config": PresetConfigs.scanned_document_clean(),
        "description": "✨ Clean document enhancement",
        "category": "Document",
        "best_for": "Invoices, receipts"
    },
    "doc_text_focus": {
        "config": PresetConfigs.scanned_document_text_focus(),
        "description": "📝 Text-focused enhancement",
        "category": "Document",
        "best_for": "Text-heavy documents"
    },
    "doc_ocr_optimized": {
        "config": PresetConfigs.scanned_document_ocr_optimized(),
        "description": "🔍 OCR optimization",
        "category": "Document",
        "best_for": "Documents for OCR"
    },
    "doc_aggressive": {
        "config": PresetConfigs.scanned_document_aggressive(),
        "description": "💪 Aggressive document enhancement",
        "category": "Document",
        "best_for": "Poor quality documents"
    },
    "doc_edge_preserving": {
        "config": PresetConfigs.scanned_document_edge_preserving(),
        "description": "🎯 Edge-preserving enhancement",
        "category": "Document",
        "best_for": "Font quality critical"
    },
    
    # Handwritten Documents
    "handwritten": {
        "config": PresetConfigs.handwritten_document_enhancement(),
        "description": "✍️ Handwritten document enhancement",
        "category": "Document",
        "best_for": "Handwritten notes, forms"
    }
}

def test_all_presets():
    """Test all available presets"""
    
    print("🎯 COMPREHENSIVE IMAGE ENHANCEMENT TEST")
    print("=" * 60)
    print(f"📁 Input: {IMAGE_PATH}")
    print(f"📁 Output: {OUTPUT_DIR}")
    print(f"📊 Testing {len(PRESETS)} presets")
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
        print("🔍 Loading and analyzing image...")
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
        categories = {}
        
        for preset_name, preset_info in PRESETS.items():
            print(f"\n🎛️  Testing {preset_name} preset...")
            print(f"   {preset_info['description']}")
            print(f"   Category: {preset_info['category']}")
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
            
            result = {
                'preset': preset_name,
                'improvement': improvement,
                'time': processing_time,
                'description': preset_info['description'],
                'category': preset_info['category'],
                'output': output_path,
                'original_quality': original_quality,
                'enhanced_quality': enhanced_quality
            }
            
            results.append(result)
            
            # Group by category
            if preset_info['category'] not in categories:
                categories[preset_info['category']] = []
            categories[preset_info['category']].append(result)
            
            print(f"   📊 {original_quality:.1f} → {enhanced_quality:.1f} ({improvement:+.1f}%)")
            print(f"   ⏱️  {processing_time:.2f}s")
            print(f"   ✅ Saved: {output_path}")
        
        # Show results by category
        print(f"\n🏆 RESULTS BY CATEGORY")
        print("=" * 60)
        
        for category, cat_results in categories.items():
            print(f"\n📂 {category.upper()} PRESETS:")
            sorted_cat_results = sorted(cat_results, key=lambda x: x['improvement'], reverse=True)
            
            for i, result in enumerate(sorted_cat_results, 1):
                medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else f"{i}."
                print(f"   {medal} {result['preset']}: {result['improvement']:+.1f}% improvement")
        
        # Overall best results
        print(f"\n🏆 OVERALL BEST RESULTS")
        print("=" * 60)
        
        sorted_results = sorted(results, key=lambda x: x['improvement'], reverse=True)
        
        for i, result in enumerate(sorted_results[:5], 1):
            medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else f"{i}."
            print(f"{medal} {result['preset']} ({result['category']}): {result['improvement']:+.1f}% improvement")
        
        best_result = sorted_results[0]
        print(f"\n🎉 Best overall result: {best_result['preset']} with {best_result['improvement']:+.1f}% improvement")
        print(f"📁 All results saved in: {OUTPUT_DIR}")
        
        # Performance analysis
        analyze_performance(results)
        
        # Create comprehensive report
        create_comprehensive_report(results, categories, best_result)
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def analyze_performance(results):
    """Analyze performance metrics"""
    
    print(f"\n📊 PERFORMANCE ANALYSIS")
    print("=" * 40)
    
    # Processing time analysis
    times = [r['time'] for r in results]
    avg_time = np.mean(times)
    min_time = min(times)
    max_time = max(times)
    
    print(f"⏱️  Processing Time:")
    print(f"   Average: {avg_time:.2f}s")
    print(f"   Fastest: {min_time:.2f}s")
    print(f"   Slowest: {max_time:.2f}s")
    
    # Find fastest/slowest
    fastest = min(results, key=lambda x: x['time'])
    slowest = max(results, key=lambda x: x['time'])
    
    print(f"   Fastest preset: {fastest['preset']} ({fastest['time']:.2f}s)")
    print(f"   Slowest preset: {slowest['preset']} ({slowest['time']:.2f}s)")
    
    # Quality improvement analysis
    improvements = [r['improvement'] for r in results]
    avg_improvement = np.mean(improvements)
    best_improvement = max(improvements)
    worst_improvement = min(improvements)
    
    print(f"\n📈 Quality Improvement:")
    print(f"   Average: {avg_improvement:+.1f}%")
    print(f"   Best: {best_improvement:+.1f}%")
    print(f"   Worst: {worst_improvement:+.1f}%")
    
    # Efficiency analysis (improvement per second)
    for result in results:
        result['efficiency'] = result['improvement'] / result['time']
    
    most_efficient = max(results, key=lambda x: x['efficiency'])
    print(f"\n⚡ Most efficient: {most_efficient['preset']} ({most_efficient['efficiency']:.1f}% per second)")

def create_comprehensive_report(results, categories, best_result):
    """Create a comprehensive report"""
    
    report_path = os.path.join(OUTPUT_DIR, "comprehensive_report.txt")
    
    with open(report_path, 'w') as f:
        f.write("🎯 COMPREHENSIVE IMAGE ENHANCEMENT REPORT\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Input Image: {IMAGE_PATH}\n")
        f.write(f"Test Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total Presets Tested: {len(results)}\n\n")
        
        # Best result
        f.write("BEST OVERALL RESULT:\n")
        f.write("-" * 30 + "\n")
        f.write(f"Preset: {best_result['preset']}\n")
        f.write(f"Category: {best_result['category']}\n")
        f.write(f"Improvement: {best_result['improvement']:+.1f}%\n")
        f.write(f"Processing Time: {best_result['time']:.2f}s\n")
        f.write(f"Output: {best_result['output']}\n\n")
        
        # Results by category
        f.write("RESULTS BY CATEGORY:\n")
        f.write("-" * 30 + "\n")
        
        for category, cat_results in categories.items():
            f.write(f"\n{category.upper()} PRESETS:\n")
            sorted_cat_results = sorted(cat_results, key=lambda x: x['improvement'], reverse=True)
            
            for i, result in enumerate(sorted_cat_results, 1):
                f.write(f"  {i}. {result['preset']}: {result['improvement']:+.1f}% improvement\n")
                f.write(f"     {result['description']}\n")
                f.write(f"     Processing time: {result['time']:.2f}s\n")
                f.write(f"     Output: {result['output']}\n\n")
        
        # All results sorted by improvement
        f.write("ALL RESULTS (SORTED BY IMPROVEMENT):\n")
        f.write("-" * 40 + "\n")
        
        sorted_results = sorted(results, key=lambda x: x['improvement'], reverse=True)
        
        for i, result in enumerate(sorted_results, 1):
            f.write(f"{i:2d}. {result['preset']:<20} | {result['improvement']:+6.1f}% | {result['time']:5.2f}s | {result['category']}\n")
        
        # Performance analysis
        times = [r['time'] for r in results]
        improvements = [r['improvement'] for r in results]
        
        f.write(f"\nPERFORMANCE SUMMARY:\n")
        f.write("-" * 30 + "\n")
        f.write(f"Average processing time: {np.mean(times):.2f}s\n")
        f.write(f"Average improvement: {np.mean(improvements):+.1f}%\n")
        f.write(f"Total processing time: {sum(times):.2f}s\n")
        
        fastest = min(results, key=lambda x: x['time'])
        slowest = max(results, key=lambda x: x['time'])
        most_efficient = max(results, key=lambda x: x['efficiency'])
        
        f.write(f"Fastest preset: {fastest['preset']} ({fastest['time']:.2f}s)\n")
        f.write(f"Slowest preset: {slowest['preset']} ({slowest['time']:.2f}s)\n")
        f.write(f"Most efficient: {most_efficient['preset']} ({most_efficient['efficiency']:.1f}%/s)\n")
        
        # Recommendations
        f.write(f"\nRECOMMENDATIONS:\n")
        f.write("-" * 20 + "\n")
        f.write("For general photos: Use 'gentle' or 'standard' presets\n")
        f.write("For portraits: Use 'portrait' or 'skin_friendly' presets\n")
        f.write("For documents: Use 'doc_intelligent' or 'doc_clean' presets\n")
        f.write("For handwritten notes: Use 'handwritten' preset\n")
        f.write("For OCR: Use 'doc_ocr_optimized' preset\n")
        f.write("For poor quality: Use 'doc_aggressive' preset\n")
        
        f.write(f"\nIMPORTANT NOTES:\n")
        f.write("- This library converts color images to grayscale\n")
        f.write("- 'Gentle' presets often look more natural visually\n")
        f.write("- Higher numerical scores don't always mean better visual quality\n")
        f.write("- Choose presets based on your specific use case\n")
    
    print(f"📋 Comprehensive report saved: {report_path}")

def quick_comparison():
    """Quick comparison of top presets"""
    
    print("🚀 QUICK COMPARISON TEST")
    print("Testing top 5 most popular presets")
    print("=" * 40)
    
    if not os.path.exists(IMAGE_PATH):
        print(f"❌ Image not found: {IMAGE_PATH}")
        return False
    
    # Top presets for quick test
    quick_presets = ["gentle", "standard", "portrait", "doc_intelligent", "vivid"]
    
    try:
        original_image = load_image(IMAGE_PATH)
        original_quality = calculate_image_quality_score(original_image)
        
        print(f"📊 Original quality: {original_quality:.1f}")
        
        results = []
        
        for preset_name in quick_presets:
            if preset_name in PRESETS:
                preset_info = PRESETS[preset_name]
                enhancer = AIImageEnhancer(preset_info['config'])
                
                start_time = time.time()
                enhanced_image = enhancer.enhance_image(original_image)
                processing_time = time.time() - start_time
                
                enhanced_quality = calculate_image_quality_score(enhanced_image)
                improvement = ((enhanced_quality - original_quality) / original_quality) * 100
                
                results.append({
                    'preset': preset_name,
                    'improvement': improvement,
                    'time': processing_time
                })
                
                print(f"✅ {preset_name}: {improvement:+.1f}% improvement ({processing_time:.2f}s)")
        
        # Show best
        best = max(results, key=lambda x: x['improvement'])
        print(f"\n🏆 Best: {best['preset']} with {best['improvement']:+.1f}% improvement")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def analyze_image_details():
    """Analyze image properties in detail"""
    
    print("🔍 DETAILED IMAGE ANALYSIS")
    print("=" * 40)
    
    if not os.path.exists(IMAGE_PATH):
        print(f"❌ Image not found: {IMAGE_PATH}")
        return False
    
    try:
        image = load_image(IMAGE_PATH)
        quality = calculate_image_quality_score(image)
        
        print(f"📁 File: {IMAGE_PATH}")
        print(f"📐 Dimensions: {image.shape}")
        print(f"📊 Quality Score: {quality:.1f}")
        
        # File properties
        file_size = os.path.getsize(IMAGE_PATH)
        print(f"💾 File Size: {file_size / (1024*1024):.2f} MB")
        
        # Image type analysis
        if len(image.shape) == 3:
            print(f"🎨 Color Channels: {image.shape[2]}")
            print("⚠️  Will be converted to grayscale")
            
            # Color analysis
            avg_r = np.mean(image[:,:,0])
            avg_g = np.mean(image[:,:,1])
            avg_b = np.mean(image[:,:,2])
            
            print(f"🔴 Average Red: {avg_r:.1f}")
            print(f"🟢 Average Green: {avg_g:.1f}")
            print(f"🔵 Average Blue: {avg_b:.1f}")
        else:
            print("⚫ Grayscale image")
        
        # Statistical analysis
        print(f"\n📊 Statistical Analysis:")
        print(f"   Mean intensity: {np.mean(image):.1f}")
        print(f"   Std deviation: {np.std(image):.1f}")
        print(f"   Min value: {np.min(image)}")
        print(f"   Max value: {np.max(image)}")
        
        # Recommend presets
        print(f"\n💡 Recommended Presets:")
        if quality < 20:
            print("   - doc_aggressive (for very poor quality)")
            print("   - doc_intelligent (for general improvement)")
        elif quality < 40:
            print("   - standard (for general enhancement)")
            print("   - doc_clean (if it's a document)")
        else:
            print("   - gentle (for natural enhancement)")
            print("   - portrait (if it's a human photo)")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def main():
    """Main function with user choice"""
    
    print("🎯 GENERAL PURPOSE IMAGE ENHANCEMENT TOOL")
    print("Choose your test type:")
    print("1. Full test - Test all presets (comprehensive)")
    print("2. Quick test - Test top 5 presets")
    print("3. Show all preset information")
    print("4. Analyze image properties")
    print("5. Performance comparison")
    
    choice = input("\nEnter your choice (1/2/3/4/5): ").strip()
    
    if choice == "2":
        quick_comparison()
    elif choice == "3":
        print("\n📋 ALL AVAILABLE PRESETS:")
        for category in ["General", "Portrait", "Document"]:
            print(f"\n{category.upper()} PRESETS:")
            for name, info in PRESETS.items():
                if info['category'] == category:
                    print(f"  {name}: {info['description']}")
                    print(f"    Best for: {info['best_for']}")
    elif choice == "4":
        analyze_image_details()
    elif choice == "5":
        print("Performance comparison is included in the full test (option 1)")
    else:
        test_all_presets()

if __name__ == "__main__":
    main() 