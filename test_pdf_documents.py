#!/usr/bin/env python3
"""
📄 PDF DOCUMENT TESTING SCRIPT
Test the world-class AI Image Enhancement Library with PDF documents
"""

import os
import sys
import time
import argparse
from pathlib import Path

# Add the library to path
sys.path.insert(0, '/root/jeevan/ai-image-enhancer')

from ai_image_enhancer.core.enhancer import AIImageEnhancer, PresetConfigs
from ai_image_enhancer.utils.image_utils import load_image, load_pdf_pages, save_image, calculate_image_quality_score
import cv2
import numpy as np

def test_pdf_enhancement_all_pages(pdf_path, output_dir="pdf_test_results_all_pages", preset_name="text_clarity"):
    """Test PDF document enhancement with all pages"""
    
    print("📄 MULTI-PAGE PDF DOCUMENT ENHANCEMENT TEST")
    print("=" * 60)
    print(f"📁 Input PDF: {pdf_path}")
    print(f"📁 Output Directory: {output_dir}")
    print(f"🎛️ Preset: {preset_name}")
    print("=" * 60)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Check if PDF exists
    if not os.path.exists(pdf_path):
        print(f"❌ PDF file not found: {pdf_path}")
        return False
    
    try:
        # Load all pages from PDF
        print("🔍 Step 1: Loading all pages from PDF...")
        pages = load_pdf_pages(pdf_path)
        print(f"   📄 Found {len(pages)} pages in PDF")
        
        # Get preset configuration
        print(f"\n🎛️ Step 2: Setting up {preset_name} preset...")
        config = _get_preset_config(preset_name)
        if not config:
            return False
        
        # Create enhancer
        enhancer = AIImageEnhancer(config)
        
        # Process each page
        all_results = []
        total_start_time = time.time()
        
        for page_num, page_image in enumerate(pages, 1):
            print(f"\n📖 Processing Page {page_num}/{len(pages)}")
            print("-" * 40)
            
            # Calculate original quality
            original_quality = calculate_image_quality_score(page_image)
            print(f"   📊 Original Quality Score: {original_quality:.1f}")
            print(f"   📐 Image Dimensions: {page_image.shape}")
            
            # Save original
            original_jpg = os.path.join(output_dir, f"page_{page_num:02d}_original.jpg")
            _save_image_safely(page_image, original_jpg)
            print(f"   ✅ Original saved: {original_jpg}")
            
            # Enhance the page
            print(f"   🚀 Enhancing page {page_num}...")
            start_time = time.time()
            enhanced_image = enhancer.enhance_image(page_image)
            processing_time = time.time() - start_time
            
            # Calculate enhanced quality
            enhanced_quality = calculate_image_quality_score(enhanced_image)
            improvement = ((enhanced_quality - original_quality) / original_quality) * 100
            
            print(f"   📊 Enhanced Quality Score: {enhanced_quality:.1f}")
            print(f"   📈 Quality Improvement: {improvement:+.1f}%")
            print(f"   ⏱️ Processing Time: {processing_time:.2f}s")
            
            # Save enhanced image
            enhanced_jpg = os.path.join(output_dir, f"page_{page_num:02d}_enhanced_{preset_name}.jpg")
            _save_image_safely(enhanced_image, enhanced_jpg)
            print(f"   ✅ Enhanced saved: {enhanced_jpg}")
            
            # Store results
            all_results.append({
                'page': page_num,
                'original_quality': original_quality,
                'enhanced_quality': enhanced_quality,
                'improvement': improvement,
                'processing_time': processing_time
            })
        
        total_processing_time = time.time() - total_start_time
        
        # Create summary report
        _create_multipage_summary_report(output_dir, pdf_path, preset_name, all_results, total_processing_time)
        
        # Summary statistics
        avg_improvement = sum(r['improvement'] for r in all_results) / len(all_results)
        total_pages = len(all_results)
        
        print("\n🎉 MULTI-PAGE PDF ENHANCEMENT COMPLETE!")
        print("=" * 60)
        print(f"📄 Total Pages Processed: {total_pages}")
        print(f"📈 Average Quality Improvement: {avg_improvement:+.1f}%")
        print(f"⚡ Total Processing Time: {total_processing_time:.2f} seconds")
        print(f"📁 All files saved in: {output_dir}")
        print("📥 Download the .jpg files for better compatibility!")
        
        return True
        
    except Exception as e:
        print(f"❌ Enhancement failed: {e}")
        return False

def test_pdf_enhancement(pdf_path, output_dir="pdf_test_results", preset_name="edge_preserving"):
    """Test PDF document enhancement with proper file handling"""
    
    print("📄 PDF DOCUMENT ENHANCEMENT TEST")
    print("=" * 50)
    print(f"📁 Input PDF: {pdf_path}")
    print(f"📁 Output Directory: {output_dir}")
    print(f"🎛️ Preset: {preset_name}")
    print("=" * 50)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Check if PDF exists
    if not os.path.exists(pdf_path):
        print(f"❌ PDF file not found: {pdf_path}")
        return False
    
    try:
        # Load and analyze original PDF
        print("🔍 Step 1: Loading PDF...")
        original_image = load_image(pdf_path)
        original_quality = calculate_image_quality_score(original_image)
        
        print(f"   📊 Original Quality Score: {original_quality:.1f}")
        print(f"   📐 Image Dimensions: {original_image.shape}")
        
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
        config = _get_preset_config(preset_name)
        if not config:
            return False
        
        # Create enhancer
        enhancer = AIImageEnhancer(config)
        
        # Enhance the document
        print("🚀 Step 3: Enhancing document...")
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
        _create_summary_report(output_dir, pdf_path, preset_name, 
                             original_quality, enhanced_quality, improvement, processing_time)
        
        print("\n🎉 PDF ENHANCEMENT COMPLETE!")
        print("=" * 50)
        print(f"📈 Quality improved by {improvement:+.1f}%")
        print(f"⚡ Processed in {processing_time:.2f} seconds")
        print(f"📁 All files saved in: {output_dir}")
        print("📥 Download the .jpg files for better compatibility!")
        
        return True
        
    except Exception as e:
        print(f"❌ Enhancement failed: {e}")
        return False

def test_multiple_presets(pdf_path, output_dir="pdf_preset_comparison"):
    """Test multiple presets on the same PDF"""
    
    print("🔬 MULTIPLE PRESET COMPARISON")
    print("=" * 50)
    
    # Available presets for scanned documents
    presets = [
        ("balanced", "🎯 Balanced enhancement (RECOMMENDED)"),
        ("poor_quality", "🔧 Poor quality documents (AGGRESSIVE)"),
        ("text_boldness", "🔤 Text boldness (FAINT TEXT)"),
        ("intelligent", "Intelligent enhancement"),
        ("edge_preserving", "🌟 Edge-preserving"),
        ("minimal", "Minimal processing"),
        ("noise_reduction", "Noise reduction focused")
    ]
    
    os.makedirs(output_dir, exist_ok=True)
    results = []
    
    # Load original once
    try:
        original_image = load_image(pdf_path)
        original_quality = calculate_image_quality_score(original_image)
        
        # Save original
        _save_image_safely(original_image, os.path.join(output_dir, "0_original.jpg"))
        
    except Exception as e:
        print(f"❌ Failed to load PDF: {e}")
        return
    
    # Test each preset
    for preset_name, description in presets:
        print(f"\n🧪 Testing: {preset_name.upper()}")
        print(f"   📝 {description}")
        
        try:
            config = _get_preset_config(preset_name)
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
            print(f"   ✅ Saved: {output_path}")
            
        except Exception as e:
            print(f"   ❌ Failed: {e}")
    
    # Summary
    if results:
        print(f"\n🏆 COMPARISON SUMMARY")
        print("=" * 50)
        results.sort(key=lambda x: x['improvement'], reverse=True)
        
        print(f"{'Preset':<15} {'Quality':<8} {'Improvement':<12} {'Time':<6}")
        print("-" * 50)
        for r in results:
            print(f"{r['name']:<15} {r['quality']:<8.1f} {r['improvement']:+.1f}% {r['time']:<6.2f}s")
        
        best = results[0]
        print(f"\n🥇 BEST: {best['name']} ({best['improvement']:+.1f}% improvement)")

def _get_preset_config(preset_name):
    """Get preset configuration by name"""
    presets = {
        "intelligent": PresetConfigs.scanned_document_intelligent,
        "text_clarity": PresetConfigs.scanned_document_text_clarity,
        "edge_preserving": PresetConfigs.scanned_document_edge_preserving,
        "noise_reduction": PresetConfigs.scanned_document_noise_reduction,
        "minimal": PresetConfigs.scanned_document_minimal,
        "aggressive": PresetConfigs.scanned_document_aggressive,
        "balanced": PresetConfigs.scanned_document_balanced,
        "poor_quality": PresetConfigs.scanned_document_poor_quality,
        "text_boldness": PresetConfigs.scanned_document_text_boldness
    }
    
    if preset_name in presets:
        return presets[preset_name]()
    else:
        print(f"❌ Unknown preset: {preset_name}")
        print(f"Available presets: {', '.join(presets.keys())}")
        return None

def _save_image_safely(image, output_path):
    """Save image with proper error handling and format conversion"""
    try:
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Convert image if needed
        from PIL import Image
        if len(image.shape) == 2:
            # Grayscale - create from array without deprecated mode parameter
            pil_image = Image.fromarray(image)
            if pil_image.mode != 'L':
                pil_image = pil_image.convert('L')
        else:
            # RGB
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

def _create_summary_report(output_dir, pdf_path, preset_name, original_quality, enhanced_quality, improvement, processing_time):
    """Create a text summary report"""
    report_path = os.path.join(output_dir, "enhancement_report.txt")
    
    try:
        with open(report_path, 'w') as f:
            f.write("📄 PDF ENHANCEMENT REPORT\n")
            f.write("=" * 40 + "\n\n")
            f.write(f"Input PDF: {pdf_path}\n")
            f.write(f"Preset Used: {preset_name}\n")
            f.write(f"Processing Time: {processing_time:.2f} seconds\n\n")
            f.write("QUALITY METRICS:\n")
            f.write(f"- Original Quality: {original_quality:.1f}\n")
            f.write(f"- Enhanced Quality: {enhanced_quality:.1f}\n")
            f.write(f"- Improvement: {improvement:+.1f}%\n\n")
            f.write("FILES CREATED:\n")
            f.write("- 1_original.jpg (original PDF converted to image)\n")
            f.write("- 1_original.png (original PDF converted to image)\n")
            f.write(f"- 2_enhanced_{preset_name}.jpg (enhanced result)\n")
            f.write(f"- 2_enhanced_{preset_name}.png (enhanced result)\n\n")
            f.write("RECOMMENDATION:\n")
            if improvement > 20:
                f.write("✅ Excellent improvement! Ready for production use.\n")
            elif improvement > 10:
                f.write("✅ Good improvement. Suitable for most documents.\n")
            elif improvement > 0:
                f.write("⚠️ Moderate improvement. Consider different preset.\n")
            else:
                f.write("❌ No improvement. Original may be better quality.\n")
        
        print(f"   📋 Report saved: {report_path}")
        
    except Exception as e:
        print(f"❌ Failed to create report: {e}")

def _create_multipage_summary_report(output_dir, pdf_path, preset_name, results, total_time):
    """Create a comprehensive summary report for multi-page processing"""
    report_path = os.path.join(output_dir, "multipage_enhancement_report.txt")
    
    try:
        with open(report_path, 'w') as f:
            f.write("📄 MULTI-PAGE PDF ENHANCEMENT REPORT\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Input PDF: {pdf_path}\n")
            f.write(f"Preset Used: {preset_name}\n")
            f.write(f"Total Pages: {len(results)}\n")
            f.write(f"Total Processing Time: {total_time:.2f} seconds\n\n")
            
            f.write("PER-PAGE RESULTS:\n")
            f.write("-" * 50 + "\n")
            for result in results:
                f.write(f"Page {result['page']:2d}: ")
                f.write(f"Quality {result['original_quality']:4.1f} → {result['enhanced_quality']:4.1f} ")
                f.write(f"({result['improvement']:+5.1f}%) ")
                f.write(f"Time: {result['processing_time']:4.1f}s\n")
            
            f.write("\nSUMMARY STATISTICS:\n")
            f.write("-" * 50 + "\n")
            avg_improvement = sum(r['improvement'] for r in results) / len(results)
            best_improvement = max(r['improvement'] for r in results)
            worst_improvement = min(r['improvement'] for r in results)
            avg_time = sum(r['processing_time'] for r in results) / len(results)
            
            f.write(f"Average Quality Improvement: {avg_improvement:+.1f}%\n")
            f.write(f"Best Improvement: {best_improvement:+.1f}%\n")
            f.write(f"Worst Improvement: {worst_improvement:+.1f}%\n")
            f.write(f"Average Processing Time: {avg_time:.1f}s per page\n")
            
            f.write("\nRECOMMENDATION:\n")
            if avg_improvement > 20:
                f.write("✅ Excellent improvement across all pages! Ready for production use.\n")
            elif avg_improvement > 10:
                f.write("✅ Good improvement on most pages. Suitable for most documents.\n")
            elif avg_improvement > 0:
                f.write("⚠️ Moderate improvement. Consider different preset or check document quality.\n")
            else:
                f.write("❌ No improvement on average. Original documents may be better quality.\n")
        
        print(f"   📋 Multi-page report saved: {report_path}")
        
    except Exception as e:
        print(f"❌ Failed to create report: {e}")

def main():
    """Main function with command line interface"""
    parser = argparse.ArgumentParser(description="Test PDF document enhancement")
    parser.add_argument("pdf_path", help="Path to PDF file to enhance")
    parser.add_argument("--preset", default="balanced", 
                       choices=["intelligent", "text_clarity", "edge_preserving", "noise_reduction", "minimal", "aggressive", "balanced", "poor_quality", "text_boldness"],
                       help="Enhancement preset to use")
    parser.add_argument("--output", default="pdf_test_results", help="Output directory")
    parser.add_argument("--compare", action="store_true", help="Test multiple presets for comparison")
    parser.add_argument("--all-pages", action="store_true", help="Process all pages in the PDF")
    
    args = parser.parse_args()
    
    print("🌟 AI IMAGE ENHANCEMENT LIBRARY - PDF TESTER")
    print("=" * 60)
    
    if args.compare:
        test_multiple_presets(args.pdf_path, args.output)
    elif args.all_pages:
        test_pdf_enhancement_all_pages(args.pdf_path, args.output, args.preset)
    else:
        test_pdf_enhancement(args.pdf_path, args.output, args.preset)

if __name__ == "__main__":
    # Default test if no arguments
    if len(sys.argv) == 1:
        # Use default PDF path
        default_pdf = "/root/jeevan/Customer_Acceptance_Letter(CRL PI).pdf"
        if os.path.exists(default_pdf):
            print("🎯 Running default PDF test (all pages)...")
            test_pdf_enhancement_all_pages(default_pdf, preset_name="balanced")
        else:
            print("📄 Usage examples:")
            print("python test_pdf_documents.py /path/to/your.pdf")
            print("python test_pdf_documents.py /path/to/your.pdf --preset text_clarity")
            print("python test_pdf_documents.py /path/to/your.pdf --all-pages")
            print("python test_pdf_documents.py /path/to/your.pdf --compare")
    else:
        main() 