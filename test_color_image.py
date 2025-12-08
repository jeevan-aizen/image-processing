#!/usr/bin/env python3
"""
🎨 COLOR IMAGE TEST SCRIPT
Simple test for color image enhancement with the AI Image Enhancer library
"""

import os
import sys
import time

# Add the library to path
sys.path.insert(0, '/root/jeevan/ai-image-enhancer')

from ai_image_enhancer import AIImageEnhancer, PresetConfigs, EnhancementConfig, UpscaleMethod, DocumentType
from ai_image_enhancer.utils.image_utils import load_image, save_image, calculate_image_quality_score, get_image_info

def test_color_image():
    """Test color image enhancement with different presets"""
    
    print("🎨 COLOR IMAGE ENHANCEMENT TEST")
    print("=" * 50)
    
    image_path = "/root/jeevan/color_image.png"
    output_dir = "color_image_results"
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        return False
    
    try:
        # Load and analyze image
        print(f"📸 Loading: {image_path}")
        original_image = load_image(image_path)
        original_quality = calculate_image_quality_score(original_image)
        image_info = get_image_info(original_image)
        
        print(f"📊 Original Quality: {original_quality:.1f}")
        print(f"📐 Dimensions: {image_info['width']}x{image_info['height']}")
        print(f"🎨 Color Mode: {image_info['color_mode']}")
        print(f"💾 Size: {image_info['size_bytes'] / 1024:.1f} KB")
        
        # Save original
        original_output = os.path.join(output_dir, "original.png")
        save_image(original_image, original_output)
        print(f"✅ Original saved: {original_output}")
        
        # Test different presets for color images
        presets_to_test = [
            ("photo_standard", PresetConfigs.photo_standard(), "🌟 Standard photo enhancement"),
            ("gentle", create_gentle_color_config(), "🌸 Gentle color enhancement"),
            ("vivid", create_vivid_color_config(), "🌈 Vivid color enhancement"),
            ("natural", create_natural_color_config(), "🍃 Natural color enhancement"),
        ]
        
        results = []
        
        for preset_name, config, description in presets_to_test:
            print(f"\n🎛️ Testing {preset_name}...")
            print(f"   {description}")
            
            # Create enhancer
            enhancer = AIImageEnhancer(config)
            
            # Enhance image
            start_time = time.time()
            enhanced_image = enhancer.enhance_image(original_image)
            processing_time = time.time() - start_time
            
            # Calculate quality improvement
            enhanced_quality = calculate_image_quality_score(enhanced_image)
            improvement = ((enhanced_quality - original_quality) / original_quality) * 100
            
            # Save result
            output_path = os.path.join(output_dir, f"enhanced_{preset_name}.png")
            save_image(enhanced_image, output_path)
            
            results.append({
                'preset': preset_name,
                'description': description,
                'improvement': improvement,
                'time': processing_time,
                'output': output_path
            })
            
            print(f"   📊 {original_quality:.1f} → {enhanced_quality:.1f} ({improvement:+.1f}%)")
            print(f"   ⏱️  {processing_time:.2f}s")
            print(f"   ✅ Saved: {output_path}")
        
        # Show results summary
        print(f"\n🏆 RESULTS SUMMARY:")
        print("-" * 50)
        
        # Sort by improvement
        sorted_results = sorted(results, key=lambda x: x['improvement'], reverse=True)
        
        for i, result in enumerate(sorted_results, 1):
            medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else "  "
            print(f"{medal} {result['preset']}: {result['improvement']:+.1f}% improvement")
        
        best_result = sorted_results[0]
        print(f"\n🎉 Best result: {best_result['preset']} with {best_result['improvement']:+.1f}% improvement")
        print(f"📁 All results saved in: {output_dir}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def create_gentle_color_config():
    """Gentle enhancement for color images"""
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

def create_vivid_color_config():
    """Vivid enhancement for color images"""
    return EnhancementConfig(
        document_type=DocumentType.PHOTO,
        upscale_method=UpscaleMethod.REALESRGAN,
        upscale_factor=3,  # More upscaling
        enable_denoising=True,
        denoise_h=8,  # Moderate denoising
        enable_contrast_enhancement=True,
        clahe_clip_limit=3.5,  # Higher contrast
        enable_gamma_correction=True,
        gamma_value=1.3,  # More gamma
        enable_binarization=False,
        enable_background_cleaning=False,
        enable_bilateral_filter=True,
        bilateral_d=9,
        bilateral_sigma_color=75.0,
        bilateral_sigma_space=75.0,
    )

def create_natural_color_config():
    """Natural enhancement for color images"""
    return EnhancementConfig(
        document_type=DocumentType.PHOTO,
        upscale_method=UpscaleMethod.REALESRGAN,
        upscale_factor=2,
        enable_denoising=True,
        denoise_h=6,
        enable_contrast_enhancement=True,
        clahe_clip_limit=1.8,  # Very gentle contrast
        enable_gamma_correction=True,
        gamma_value=1.05,  # Minimal gamma
        enable_binarization=False,
        enable_background_cleaning=False,
        enable_bilateral_filter=True,
        bilateral_d=11,  # Smoothing
        bilateral_sigma_color=60.0,
        bilateral_sigma_space=60.0,
    )

def quick_color_test():
    """Quick single test with the best preset"""
    print("🚀 Quick Color Test")
    print("Using gentle preset (worked best for human images)")
    
    image_path = "/root/jeevan/color_image.png"
    
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        return False
    
    try:
        # Use gentle config
        enhancer = AIImageEnhancer(create_gentle_color_config())
        
        # Enhance
        print("🔄 Enhancing...")
        start_time = time.time()
        enhanced_image = enhancer.enhance_image_from_path(image_path)
        processing_time = time.time() - start_time
        
        # Save result
        output_path = "quick_enhanced_color.png"
        enhancer.save_enhanced_image(enhanced_image, output_path)
        
        print(f"✅ Enhanced image saved: {output_path}")
        print(f"⏱️  Processing time: {processing_time:.2f}s")
        print("🎉 Color image enhancement complete!")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

if __name__ == "__main__":
    choice = input("Choose test: (1) Full test with all presets, (2) Quick test with gentle preset [1/2]: ").strip()
    
    if choice == "2":
        quick_color_test()
    else:
        test_color_image() 