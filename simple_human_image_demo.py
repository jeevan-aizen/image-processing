#!/usr/bin/env python3
"""
🎨 SIMPLE HUMAN IMAGE DEMO
Easy-to-use examples for testing the AI Image Enhancer with human images
"""

import os
import sys
import time

# Add the library to path
sys.path.insert(0, '/root/jeevan/ai-image-enhancer')

from ai_image_enhancer import AIImageEnhancer, PresetConfigs, EnhancementConfig, UpscaleMethod, DocumentType
from ai_image_enhancer.utils.image_utils import load_image, save_image, calculate_image_quality_score

def demo_1_basic_enhancement():
    """Demo 1: Basic human image enhancement"""
    print("🎨 DEMO 1: Basic Human Image Enhancement")
    print("=" * 50)
    
    image_path = "/root/jeevan/human_1.png"
    output_dir = "demo_1_basic"
    
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # Load image
        print(f"📸 Loading: {image_path}")
        original_image = load_image(image_path)
        original_quality = calculate_image_quality_score(original_image)
        print(f"📊 Original quality: {original_quality:.1f}")
        
        # Basic enhancement using photo preset
        print("🔄 Enhancing with photo preset...")
        enhancer = AIImageEnhancer(PresetConfigs.photo_standard())
        
        start_time = time.time()
        enhanced_image = enhancer.enhance_image(original_image)
        processing_time = time.time() - start_time
        
        # Calculate improvement
        enhanced_quality = calculate_image_quality_score(enhanced_image)
        improvement = ((enhanced_quality - original_quality) / original_quality) * 100
        
        # Save results
        original_output = os.path.join(output_dir, "original.png")
        enhanced_output = os.path.join(output_dir, "enhanced.png")
        
        save_image(original_image, original_output)
        save_image(enhanced_image, enhanced_output)
        
        print(f"✅ Enhancement complete!")
        print(f"📈 Quality improvement: {improvement:+.1f}%")
        print(f"⏱️  Processing time: {processing_time:.2f}s")
        print(f"📁 Results saved in: {output_dir}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def demo_2_multiple_presets():
    """Demo 2: Test multiple enhancement presets"""
    print("\n🎨 DEMO 2: Multiple Enhancement Presets")
    print("=" * 50)
    
    image_path = "/root/jeevan/human_1.png"
    output_dir = "demo_2_presets"
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Different presets for human images
    presets = {
        "gentle": create_gentle_config(),
        "portrait": create_portrait_config(),
        "high_quality": create_high_quality_config(),
        "skin_friendly": create_skin_friendly_config()
    }
    
    try:
        original_image = load_image(image_path)
        original_quality = calculate_image_quality_score(original_image)
        
        # Save original
        save_image(original_image, os.path.join(output_dir, "original.png"))
        
        results = []
        
        for preset_name, config in presets.items():
            print(f"\n🔄 Testing {preset_name} preset...")
            
            enhancer = AIImageEnhancer(config)
            start_time = time.time()
            enhanced_image = enhancer.enhance_image(original_image)
            processing_time = time.time() - start_time
            
            enhanced_quality = calculate_image_quality_score(enhanced_image)
            improvement = ((enhanced_quality - original_quality) / original_quality) * 100
            
            # Save result
            output_path = os.path.join(output_dir, f"enhanced_{preset_name}.png")
            save_image(enhanced_image, output_path)
            
            results.append({
                'preset': preset_name,
                'improvement': improvement,
                'time': processing_time
            })
            
            print(f"   📊 {original_quality:.1f} → {enhanced_quality:.1f} ({improvement:+.1f}%)")
            print(f"   ⏱️  {processing_time:.2f}s")
        
        # Summary
        print(f"\n🏆 RESULTS SUMMARY:")
        best_preset = max(results, key=lambda x: x['improvement'])
        for result in results:
            marker = "🥇" if result == best_preset else "  "
            print(f"{marker} {result['preset']}: {result['improvement']:+.1f}% improvement")
        
        print(f"\n📁 All results saved in: {output_dir}")
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def demo_3_custom_config():
    """Demo 3: Custom configuration for human images"""
    print("\n🎨 DEMO 3: Custom Configuration")
    print("=" * 50)
    
    image_path = "/root/jeevan/human_1.png"
    output_dir = "demo_3_custom"
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Create custom config optimized for human images
    custom_config = EnhancementConfig(
        document_type=DocumentType.PHOTO,
        upscale_method=UpscaleMethod.REALESRGAN,
        upscale_factor=2,  # Moderate upscaling
        enable_denoising=True,
        denoise_h=7,  # Gentle denoising
        enable_contrast_enhancement=True,
        clahe_clip_limit=2.0,  # Mild contrast enhancement
        enable_gamma_correction=True,
        gamma_value=1.1,  # Subtle brightness adjustment
        enable_binarization=False,  # No binarization for photos
        enable_background_cleaning=False,  # No background cleaning
        enable_bilateral_filter=True,  # Skin smoothing
        bilateral_d=9,
        bilateral_sigma_color=60.0,
        bilateral_sigma_space=60.0,
    )
    
    try:
        original_image = load_image(image_path)
        original_quality = calculate_image_quality_score(original_image)
        
        print("🔄 Enhancing with custom configuration...")
        enhancer = AIImageEnhancer(custom_config)
        
        start_time = time.time()
        enhanced_image = enhancer.enhance_image(original_image)
        processing_time = time.time() - start_time
        
        enhanced_quality = calculate_image_quality_score(enhanced_image)
        improvement = ((enhanced_quality - original_quality) / original_quality) * 100
        
        # Save results
        save_image(original_image, os.path.join(output_dir, "original.png"))
        save_image(enhanced_image, os.path.join(output_dir, "enhanced_custom.png"))
        
        print(f"✅ Custom enhancement complete!")
        print(f"📈 Quality improvement: {improvement:+.1f}%")
        print(f"⏱️  Processing time: {processing_time:.2f}s")
        print(f"📁 Results saved in: {output_dir}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def demo_4_batch_processing():
    """Demo 4: Batch processing multiple images"""
    print("\n🎨 DEMO 4: Batch Processing")
    print("=" * 50)
    
    # Add more image paths as needed
    image_paths = [
        "/root/jeevan/human_1.png",
        # Add more paths here when you have more images
    ]
    
    output_dir = "demo_4_batch"
    os.makedirs(output_dir, exist_ok=True)
    
    enhancer = AIImageEnhancer(PresetConfigs.photo_standard())
    
    successful = 0
    total = len(image_paths)
    
    for i, image_path in enumerate(image_paths, 1):
        print(f"\n📸 Processing {i}/{total}: {os.path.basename(image_path)}")
        
        if not os.path.exists(image_path):
            print(f"⚠️  Skipping - file not found: {image_path}")
            continue
        
        try:
            original_image = load_image(image_path)
            original_quality = calculate_image_quality_score(original_image)
            
            start_time = time.time()
            enhanced_image = enhancer.enhance_image(original_image)
            processing_time = time.time() - start_time
            
            enhanced_quality = calculate_image_quality_score(enhanced_image)
            improvement = ((enhanced_quality - original_quality) / original_quality) * 100
            
            # Save with descriptive name
            image_name = os.path.splitext(os.path.basename(image_path))[0]
            output_path = os.path.join(output_dir, f"enhanced_{image_name}.png")
            save_image(enhanced_image, output_path)
            
            print(f"   📊 {original_quality:.1f} → {enhanced_quality:.1f} ({improvement:+.1f}%)")
            print(f"   ⏱️  {processing_time:.2f}s")
            print(f"   ✅ Saved: {output_path}")
            
            successful += 1
            
        except Exception as e:
            print(f"   ❌ Failed: {e}")
    
    print(f"\n🏆 Batch processing complete: {successful}/{total} images processed")
    return successful == total

def quick_enhance_image(image_path, output_path=None, preset="standard"):
    """Quick function to enhance a single image"""
    if output_path is None:
        base_name = os.path.splitext(image_path)[0]
        output_path = f"{base_name}_enhanced.png"
    
    presets = {
        "standard": PresetConfigs.photo_standard(),
        "gentle": create_gentle_config(),
        "portrait": create_portrait_config(),
        "high_quality": create_high_quality_config(),
        "skin_friendly": create_skin_friendly_config()
    }
    
    config = presets.get(preset, PresetConfigs.photo_standard())
    
    try:
        enhancer = AIImageEnhancer(config)
        enhanced_image = enhancer.enhance_image_from_path(image_path)
        enhancer.save_enhanced_image(enhanced_image, output_path)
        
        print(f"✅ Enhanced image saved: {output_path}")
        return True
        
    except Exception as e:
        print(f"❌ Error enhancing image: {e}")
        return False

# Helper functions to create configs
def create_gentle_config():
    """Gentle enhancement config"""
    return EnhancementConfig(
        document_type=DocumentType.PHOTO,
        upscale_method=UpscaleMethod.REALESRGAN,
        upscale_factor=2,
        enable_denoising=True,
        denoise_h=5,
        enable_contrast_enhancement=True,
        clahe_clip_limit=2.0,
        enable_gamma_correction=True,
        gamma_value=1.1,
        enable_binarization=False,
        enable_background_cleaning=False,
        enable_bilateral_filter=True,
        bilateral_d=7,
        bilateral_sigma_color=50.0,
        bilateral_sigma_space=50.0,
    )

def create_portrait_config():
    """Portrait-optimized config"""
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

def create_high_quality_config():
    """High-quality config"""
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

def create_skin_friendly_config():
    """Skin-friendly config"""
    return EnhancementConfig(
        document_type=DocumentType.PHOTO,
        upscale_method=UpscaleMethod.REALESRGAN,
        upscale_factor=2,
        enable_denoising=True,
        denoise_h=6,
        enable_contrast_enhancement=True,
        clahe_clip_limit=1.8,
        enable_gamma_correction=True,
        gamma_value=1.05,
        enable_binarization=False,
        enable_background_cleaning=False,
        enable_bilateral_filter=True,
        bilateral_d=15,
        bilateral_sigma_color=80.0,
        bilateral_sigma_space=80.0,
    )

def main():
    """Run all demos"""
    print("🚀 AI IMAGE ENHANCER - HUMAN IMAGE DEMOS")
    print("Testing with your PNG image: /root/jeevan/human_1.png")
    print("=" * 60)
    
    # Check if the image exists
    if not os.path.exists("/root/jeevan/human_1.png"):
        print("❌ Image not found: /root/jeevan/human_1.png")
        print("Please make sure the image exists at this path.")
        return
    
    demos = [
        demo_1_basic_enhancement,
        demo_2_multiple_presets,
        demo_3_custom_config,
        demo_4_batch_processing
    ]
    
    successful_demos = 0
    
    for demo in demos:
        try:
            if demo():
                successful_demos += 1
        except Exception as e:
            print(f"❌ Demo failed: {e}")
    
    print(f"\n🎉 DEMOS COMPLETE!")
    print(f"📊 Successfully completed: {successful_demos}/{len(demos)} demos")
    
    if successful_demos == len(demos):
        print("✅ All demos completed successfully!")
        print("🎨 The AI Image Enhancer works excellently with human PNG images!")
    else:
        print("⚠️  Some demos failed. Check the error messages above.")
    
    print("\n📁 Check the following directories for results:")
    print("   - demo_1_basic/")
    print("   - demo_2_presets/")
    print("   - demo_3_custom/")
    print("   - demo_4_batch/")

if __name__ == "__main__":
    main() 