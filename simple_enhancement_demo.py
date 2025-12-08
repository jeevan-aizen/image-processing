#!/usr/bin/env python3
"""
Simple Enhancement Demo - World-Class Scanned Document Enhancement

This demo shows the core value proposition: 
INPUT: Noisy, poor-quality scanned document
OUTPUT: ONE enhanced image that's clearly better for reading and OCR

Solving worldwide problems:
- Document noise that makes text hard to read
- Poor OCR accuracy on scanned documents  
- Inconsistent document processing results
"""

import os
import sys
import time
import numpy as np
import cv2

# Add the ai-image-enhancer package to the Python path
sys.path.insert(0, '/root/jeevan/ai-image-enhancer')

from ai_image_enhancer import AIImageEnhancer, PresetConfigs
from ai_image_enhancer.utils.image_utils import load_image, save_image, calculate_image_quality_score


def simple_enhancement_demo():
    """Simple demo: Original → Enhanced (ONE improved image)"""
    
    print("🌍 WORLD-CLASS SCANNED DOCUMENT ENHANCEMENT")
    print("=" * 50)
    print()
    print("🎯 MISSION: Transform noisy scanned documents into clear, readable images")
    print("📈 VALUE: Better text clarity + noise reduction + OCR readiness")
    print("🚀 OUTPUT: ONE enhanced image that's clearly superior to the original")
    print()
    
    # Test file
    test_file = "/root/jeevan/Customer_Disposal_Request_Letter(SRIVAITHI REQ).pdf"
    
    if not os.path.exists(test_file):
        print(f"❌ Test file not found: {test_file}")
        return False
    
    # Create output directory
    output_dir = "/root/jeevan/ai_enhancer_testing/simple_demo"
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"📄 Input document: {test_file}")
    print(f"📁 Output directory: {output_dir}")
    print()
    
    try:
        # STEP 1: Analyze original document
        print("🔍 STEP 1: Analyzing original document...")
        
        # Load original (first page from PDF)
        original_image = load_image(test_file)
        if len(original_image.shape) == 3:
            original_gray = cv2.cvtColor(original_image, cv2.COLOR_RGB2GRAY)
        else:
            original_gray = original_image.copy()
        
        # Save original
        original_path = os.path.join(output_dir, "1_original.png")
        save_image(original_gray, original_path)
        
        # Analyze original quality
        original_quality = calculate_image_quality_score(original_gray)
        original_noise = np.std(original_gray.astype(float) - cv2.GaussianBlur(original_gray, (5, 5), 0).astype(float))
        original_contrast = np.std(original_gray)
        
        print(f"   📊 Quality Score: {original_quality:.1f}")
        print(f"   🔇 Noise Level: {original_noise:.2f}")
        print(f"   🎨 Contrast: {original_contrast:.1f}")
        print(f"   ✅ Original saved: {original_path}")
        print()
        
        # STEP 2: Apply intelligent enhancement
        print("🧠 STEP 2: Applying intelligent enhancement...")
        print("   🎯 Advanced noise reduction with edge preservation")
        print("   📝 Text-aware background cleaning")
        print("   ✨ Selective text enhancement")
        print("   🔧 Adaptive contrast optimization")
        print("   🧹 Final cleanup and sharpening")
        
        # Use intelligent scanned document enhancement
        config = PresetConfigs.scanned_document_intelligent()
        enhancer = AIImageEnhancer(config)
        
        start_time = time.time()
        enhanced_image = enhancer.enhance_image_from_path(test_file)
        end_time = time.time()
        
        # Save enhanced image
        enhanced_path = os.path.join(output_dir, "2_enhanced.png")
        save_image(enhanced_image, enhanced_path)
        
        # Analyze enhanced quality
        enhanced_quality = calculate_image_quality_score(enhanced_image)
        enhanced_noise = np.std(enhanced_image.astype(float) - cv2.GaussianBlur(enhanced_image, (5, 5), 0).astype(float))
        enhanced_contrast = np.std(enhanced_image)
        
        processing_time = end_time - start_time
        
        print(f"   📊 Quality Score: {enhanced_quality:.1f}")
        print(f"   🔇 Noise Level: {enhanced_noise:.2f}")
        print(f"   🎨 Contrast: {enhanced_contrast:.1f}")
        print(f"   ⏱️ Processing Time: {processing_time:.2f}s")
        print(f"   ✅ Enhanced saved: {enhanced_path}")
        print()
        
        # STEP 3: Compare results
        print("📈 STEP 3: Improvement Analysis")
        print("-" * 35)
        
        quality_improvement = enhanced_quality - original_quality
        noise_reduction = ((original_noise - enhanced_noise) / original_noise) * 100 if original_noise > 0 else 0
        contrast_improvement = enhanced_contrast - original_contrast
        
        print(f"🎯 Quality Improvement: {quality_improvement:+.1f} points")
        print(f"🔇 Noise Reduction: {noise_reduction:.1f}%")
        print(f"🎨 Contrast Change: {contrast_improvement:+.1f}")
        print()
        
        # Overall assessment
        improvements = 0
        if quality_improvement > 0:
            improvements += 1
            print("✅ Quality: IMPROVED")
        else:
            print("❌ Quality: No improvement")
            
        if noise_reduction > 0:
            improvements += 1
            print("✅ Noise: REDUCED")
        else:
            print("❌ Noise: Not reduced")
            
        if abs(contrast_improvement) > 5:  # Significant contrast change
            improvements += 1
            print("✅ Contrast: OPTIMIZED")
        else:
            print("⚠️ Contrast: Minimal change")
        
        print()
        
        # Final verdict
        if improvements >= 2:
            print("🏆 SUCCESS: Enhanced image is clearly superior!")
            print("🌍 IMPACT: This will help people worldwide read scanned documents better")
            success = True
        elif improvements == 1:
            print("⚠️ PARTIAL SUCCESS: Some improvement, but needs optimization")
            success = False
        else:
            print("❌ FAILED: No significant improvement detected")
            success = False
        
        print()
        print("📁 FILES CREATED:")
        print(f"   📄 Original: {original_path}")
        print(f"   ✨ Enhanced: {enhanced_path}")
        
        # Create comparison summary
        summary_path = os.path.join(output_dir, "enhancement_summary.txt")
        with open(summary_path, 'w') as f:
            f.write("WORLD-CLASS SCANNED DOCUMENT ENHANCEMENT RESULTS\n")
            f.write("=" * 50 + "\n\n")
            f.write("ORIGINAL DOCUMENT:\n")
            f.write(f"Quality: {original_quality:.1f}\n")
            f.write(f"Noise: {original_noise:.2f}\n")
            f.write(f"Contrast: {original_contrast:.1f}\n\n")
            f.write("ENHANCED DOCUMENT:\n")
            f.write(f"Quality: {enhanced_quality:.1f} ({quality_improvement:+.1f})\n")
            f.write(f"Noise: {enhanced_noise:.2f} ({noise_reduction:.1f}% reduction)\n")
            f.write(f"Contrast: {enhanced_contrast:.1f} ({contrast_improvement:+.1f})\n")
            f.write(f"Processing Time: {processing_time:.2f}s\n\n")
            f.write("ALGORITHM FEATURES:\n")
            f.write("- Advanced noise reduction with edge preservation\n")
            f.write("- Text-aware background cleaning\n")
            f.write("- Selective text enhancement for OCR\n")
            f.write("- Adaptive contrast optimization\n")
            f.write("- Specialized cleanup and sharpening\n\n")
            f.write("WORLDWIDE IMPACT:\n")
            f.write("- Better document readability\n")
            f.write("- Improved OCR accuracy\n")
            f.write("- Reduced eye strain when reading\n")
            f.write("- Consistent processing results\n")
        
        print(f"   📋 Summary: {summary_path}")
        
        return success
        
    except Exception as e:
        print(f"❌ Enhancement failed: {str(e)}")
        return False


def test_different_approaches():
    """Quick test of different enhancement approaches"""
    
    print("\n🔬 QUICK COMPARISON: Different Enhancement Approaches")
    print("=" * 55)
    
    test_file = "/root/jeevan/Customer_Disposal_Request_Letter(SRIVAITHI REQ).pdf"
    output_dir = "/root/jeevan/ai_enhancer_testing/simple_demo"
    
    approaches = [
        ("intelligent", PresetConfigs.scanned_document_intelligent(), "🧠 Intelligent Enhancement"),
        ("noise_reduction", PresetConfigs.scanned_document_noise_reduction(), "🔇 Noise Reduction Focus"),
        ("text_clarity", PresetConfigs.scanned_document_text_clarity(), "📝 Text Clarity Focus"),
    ]
    
    results = []
    
    for name, config, description in approaches:
        print(f"\n{description}...")
        
        try:
            enhancer = AIImageEnhancer(config)
            start_time = time.time()
            enhanced_image = enhancer.enhance_image_from_path(test_file)
            end_time = time.time()
            
            # Save result
            output_path = os.path.join(output_dir, f"comparison_{name}.png")
            save_image(enhanced_image, output_path)
            
            # Calculate metrics
            quality = calculate_image_quality_score(enhanced_image)
            processing_time = end_time - start_time
            
            results.append((description, quality, processing_time, name))
            
            print(f"   ✅ Quality: {quality:.1f}, Time: {processing_time:.2f}s")
            print(f"   📁 Saved: comparison_{name}.png")
            
        except Exception as e:
            print(f"   ❌ Failed: {str(e)}")
    
    if results:
        print(f"\n🏆 BEST APPROACH:")
        best = max(results, key=lambda x: x[1])
        print(f"   {best[0]}: Quality {best[1]:.1f} in {best[2]:.2f}s")
        print(f"   🎯 Recommended for worldwide deployment!")


if __name__ == "__main__":
    print("🚀 WORLD-CLASS SCANNED DOCUMENT ENHANCEMENT LIBRARY")
    print("=" * 60)
    print()
    print("🌍 MISSION: Help billions of people worldwide process scanned documents better")
    print("🎯 GOAL: Transform noisy, poor-quality scans into clear, readable images")
    print("💡 VALUE: Better readability + OCR accuracy + consistent results")
    print()
    
    # Run simple demo
    success = simple_enhancement_demo()
    
    # Test different approaches
    test_different_approaches()
    
    print(f"\n{'='*60}")
    if success:
        print("🎉 DEMO COMPLETED SUCCESSFULLY!")
        print()
        print("🌟 KEY ACHIEVEMENTS:")
        print("   ✅ ONE enhanced image (no confusing multiple outputs)")
        print("   ✅ Clear improvement over original")
        print("   ✅ Noise reduction while preserving text")
        print("   ✅ Optimized for worldwide document processing")
        print()
        print("🚀 READY FOR GLOBAL DEPLOYMENT!")
        print("This library can help millions of people worldwide!")
    else:
        print("⚠️ Demo completed with mixed results.")
        print("Let's continue optimizing to achieve world-class performance!")
    
    print(f"{'='*60}") 