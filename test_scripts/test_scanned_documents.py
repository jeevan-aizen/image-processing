#!/usr/bin/env python3
"""
📄 SCANNED DOCUMENT ENHANCEMENT TEST SCRIPT
Easy-to-use test script for enhancing scanned documents, invoices, receipts, forms, etc.

HOW TO USE:
1. Change the IMAGE_PATH to your document image
2. Run: python test_scanned_documents.py
3. Check the results in the output folder

SUPPORTED FORMATS: JPG, PNG, PDF, TIFF, BMP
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
IMAGE_PATH = "/path/to/your/scanned_document.pdf"  # Change this to your image path
OUTPUT_DIR = "scanned_document_results"

# ==========================================
# 📋 AVAILABLE PRESETS FOR SCANNED DOCUMENTS
# ==========================================
PRESETS = {
    "intelligent": {
        "config": PresetConfigs.scanned_document_intelligent(),
        "description": "🧠 Smart enhancement with noise reduction",
        "best_for": "General scanned documents with noise"
    },
    "clean": {
        "config": PresetConfigs.scanned_document_clean(),
        "description": "✨ Clean enhancement with background cleaning",
        "best_for": "Invoices, receipts, simple documents"
    },
    "text_focus": {
        "config": PresetConfigs.scanned_document_text_focus(),
        "description": "📝 Text-focused enhancement",
        "best_for": "Text-heavy documents, forms, contracts"
    },
    "ocr_optimized": {
        "config": PresetConfigs.scanned_document_ocr_optimized(),
        "description": "🔍 OCR preprocessing optimization",
        "best_for": "Documents for OCR/text recognition"
    },
    "aggressive": {
        "config": PresetConfigs.scanned_document_aggressive(),
        "description": "💪 Heavy enhancement for poor quality",
        "best_for": "Low-quality scans, old documents, faded text"
    },
    "edge_preserving": {
        "config": PresetConfigs.scanned_document_edge_preserving(),
        "description": "🎯 Edge-preserving enhancement",
        "best_for": "Documents where font quality is critical"
    }
}

def test_scanned_document():
    """Test scanned document enhancement with different presets"""
    
    print("📄 SCANNED DOCUMENT ENHANCEMENT TEST")
    print("=" * 60)
    print(f"📁 Input: {IMAGE_PATH}")
    print(f"📁 Output: {OUTPUT_DIR}")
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
        print("🔍 Loading and analyzing document...")
        original_image = load_image(IMAGE_PATH)
        original_quality = calculate_image_quality_score(original_image)
        
        print(f"📊 Original quality score: {original_quality:.1f}")
        print(f"📐 Image dimensions: {original_image.shape}")
        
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
            
            # Enhance document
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
        
        # Create summary report
        create_summary_report(results, sorted_results[0])
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def quick_test():
    """Quick test with the intelligent preset (recommended for most documents)"""
    
    print("🚀 QUICK SCANNED DOCUMENT TEST")
    print("Using intelligent preset (recommended for most documents)")
    print("=" * 50)
    
    if not os.path.exists(IMAGE_PATH):
        print(f"❌ Image not found: {IMAGE_PATH}")
        print("💡 Please change IMAGE_PATH in the script to your image file")
        return False
    
    try:
        # Use intelligent preset
        enhancer = AIImageEnhancer(PresetConfigs.scanned_document_intelligent())
        
        print("🔄 Enhancing document...")
        start_time = time.time()
        enhanced_image = enhancer.enhance_image_from_path(IMAGE_PATH)
        processing_time = time.time() - start_time
        
        # Save result
        output_path = "quick_enhanced_document.png"
        enhancer.save_enhanced_image(enhanced_image, output_path)
        
        print(f"✅ Enhanced document saved: {output_path}")
        print(f"⏱️  Processing time: {processing_time:.2f}s")
        print("🎉 Document enhancement complete!")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def create_summary_report(results, best_result):
    """Create a summary report of the enhancement results"""
    
    report_path = os.path.join(OUTPUT_DIR, "enhancement_report.txt")
    
    with open(report_path, 'w') as f:
        f.write("📄 SCANNED DOCUMENT ENHANCEMENT REPORT\n")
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
        f.write("- Use 'intelligent' preset for most scanned documents\n")
        f.write("- Use 'ocr_optimized' preset if you need OCR processing\n")
        f.write("- Use 'aggressive' preset for very poor quality documents\n")
        f.write("- Use 'clean' preset for simple invoices and receipts\n")
    
    print(f"📋 Report saved: {report_path}")

def main():
    """Main function with user choice"""
    
    print("🎯 SCANNED DOCUMENT ENHANCEMENT TOOL")
    print("Choose your test type:")
    print("1. Full test - Test all presets (recommended)")
    print("2. Quick test - Test intelligent preset only")
    print("3. Show preset information")
    
    choice = input("\nEnter your choice (1/2/3): ").strip()
    
    if choice == "2":
        quick_test()
    elif choice == "3":
        print("\n📋 AVAILABLE PRESETS:")
        for name, info in PRESETS.items():
            print(f"\n{name.upper()}:")
            print(f"  {info['description']}")
            print(f"  Best for: {info['best_for']}")
    else:
        test_scanned_document()

if __name__ == "__main__":
    main() 