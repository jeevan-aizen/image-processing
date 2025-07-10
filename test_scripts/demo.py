#!/usr/bin/env python3
"""
🎬 DEMO SCRIPT - AI Image Enhancer Features
Demonstrates all library features without requiring external image files.

This script:
- Shows all available presets
- Demonstrates configuration options
- Explains capabilities
- Provides usage examples
"""

import os
import sys
import time
import numpy as np

# Add the library to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from ai_image_enhancer import AIImageEnhancer, PresetConfigs, EnhancementConfig
from ai_image_enhancer.utils.image_utils import calculate_image_quality_score

def show_all_presets():
    """Show all available presets with descriptions"""
    
    print("🎛️  ALL AVAILABLE PRESETS")
    print("=" * 50)
    
    presets = {
        "General Enhancement": {
            "gentle": "😊 Natural-looking enhancement",
            "standard": "⚡ Balanced enhancement",
            "high_quality": "💎 Professional-grade enhancement",
            "vivid": "🌈 High contrast enhancement",
            "natural": "🌿 Realistic enhancement"
        },
        "Portrait Enhancement": {
            "portrait": "👨 Professional portrait optimization",
            "skin_friendly": "🌟 Skin texture preservation"
        },
        "Document Enhancement": {
            "scanned_document_intelligent": "🧠 Smart document enhancement",
            "scanned_document_clean": "✨ Clean backgrounds and text",
            "scanned_document_text_focus": "📝 Text clarity optimization",
            "scanned_document_ocr_optimized": "🔍 OCR preprocessing",
            "scanned_document_aggressive": "💪 Heavy enhancement for poor quality",
            "scanned_document_edge_preserving": "🎯 Font quality preservation",
            "handwritten_document_enhancement": "✍️ Handwritten document optimization"
        }
    }
    
    for category, category_presets in presets.items():
        print(f"\n📂 {category.upper()}:")
        for preset_name, description in category_presets.items():
            print(f"   {preset_name}")
            print(f"   {description}")
            print()

def show_configuration_options():
    """Show configuration options available"""
    
    print("⚙️  CONFIGURATION OPTIONS")
    print("=" * 40)
    
    print("🎯 Enhancement Methods:")
    print("   - AI_UPSCALING: Real-ESRGAN AI upscaling")
    print("   - DENOISING: Noise reduction")
    print("   - CONTRAST_ENHANCEMENT: Contrast adjustment")
    print("   - GAMMA_CORRECTION: Gamma correction")
    print("   - BINARIZATION: Black/white conversion")
    print()
    
    print("📄 Document Types:")
    print("   - PHOTO: Natural photographs")
    print("   - SCANNED_DOCUMENT: Scanned documents")
    print("   - HANDWRITTEN_DOCUMENT: Handwritten notes")
    print()
    
    print("🎨 AI Upscaling Models:")
    print("   - RealESRGAN_x4plus: General purpose 4x upscaling")
    print("   - RealESRGAN_x2plus: 2x upscaling")
    print("   - RealESRGAN_x4plus_anime_6B: Anime/illustration optimized")
    print()
    
    print("🔧 Adjustable Parameters:")
    print("   - contrast_factor: Contrast adjustment (0.5-2.0)")
    print("   - gamma_value: Gamma correction (0.5-2.0)")
    print("   - noise_reduction_strength: Denoising strength (0-100)")
    print("   - ai_upscaling_factor: Upscaling factor (1-4)")
    print()

def demonstrate_custom_config():
    """Demonstrate custom configuration creation"""
    
    print("🛠️  CUSTOM CONFIGURATION EXAMPLE")
    print("=" * 40)
    
    print("Creating a custom configuration:")
    print()
    
    # Show code example
    code_example = '''
# Custom configuration example
from ai_image_enhancer import EnhancementConfig
from ai_image_enhancer.core.config import EnhancementMethod, DocumentType

custom_config = EnhancementConfig(
    enhancement_methods=[
        EnhancementMethod.AI_UPSCALING,
        EnhancementMethod.DENOISING,
        EnhancementMethod.CONTRAST_ENHANCEMENT
    ],
    document_type=DocumentType.PHOTO,
    ai_upscaling_factor=2,
    contrast_factor=1.2,
    noise_reduction_strength=30,
    gamma_value=1.1
)

# Use custom config
enhancer = AIImageEnhancer(custom_config)
'''
    
    print(code_example)
    print("This creates a custom enhancement with:")
    print("   - 2x AI upscaling")
    print("   - Moderate denoising")
    print("   - 20% contrast boost")
    print("   - Slight gamma correction")
    print()

def show_supported_formats():
    """Show supported file formats"""
    
    print("📁 SUPPORTED FILE FORMATS")
    print("=" * 35)
    
    formats = {
        "Input Formats": [
            "📄 PDF - Portable Document Format",
            "🖼️ PNG - Portable Network Graphics",
            "📸 JPG/JPEG - Joint Photographic Experts Group",
            "🏞️ TIFF - Tagged Image File Format",
            "🎨 BMP - Bitmap Image File",
            "🌐 WebP - Web Picture Format"
        ],
        "Output Formats": [
            "🖼️ PNG - Primary output format",
            "📸 JPG - Alternative output format",
            "🏞️ TIFF - High quality output",
            "🎨 BMP - Uncompressed output"
        ]
    }
    
    for format_type, format_list in formats.items():
        print(f"\n{format_type}:")
        for format_item in format_list:
            print(f"   {format_item}")
    
    print()

def demonstrate_batch_processing():
    """Show batch processing example"""
    
    print("📦 BATCH PROCESSING EXAMPLE")
    print("=" * 35)
    
    batch_code = '''
# Batch processing example
import os
from ai_image_enhancer import AIImageEnhancer, PresetConfigs

# Create enhancer
enhancer = AIImageEnhancer(PresetConfigs.gentle_enhancement())

# Process multiple images
image_folder = "input_images"
output_folder = "enhanced_images"

for filename in os.listdir(image_folder):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        input_path = os.path.join(image_folder, filename)
        output_path = os.path.join(output_folder, f"enhanced_{filename}")
        
        # Enhance image
        enhanced_image = enhancer.enhance_image_from_path(input_path)
        enhancer.save_enhanced_image(enhanced_image, output_path)
        
        print(f"Enhanced: {filename}")
'''
    
    print(batch_code)
    print("This example processes all images in a folder and saves")
    print("enhanced versions with 'enhanced_' prefix.")
    print()

def show_performance_tips():
    """Show performance optimization tips"""
    
    print("🚀 PERFORMANCE TIPS")
    print("=" * 25)
    
    tips = [
        "💡 Use gentle presets for faster processing",
        "💡 Lower AI upscaling factors process faster",
        "💡 Disable unnecessary enhancement methods",
        "💡 Process smaller images when possible",
        "💡 Use batch processing for multiple images",
        "💡 Monitor memory usage with large images",
        "💡 Consider using quick test scripts first"
    ]
    
    for tip in tips:
        print(f"   {tip}")
    
    print()

def show_best_practices():
    """Show best practices for using the library"""
    
    print("✅ BEST PRACTICES")
    print("=" * 25)
    
    practices = [
        "🎯 Choose presets based on your image type",
        "🎯 Test multiple presets to find the best result",
        "🎯 Check visual quality, not just numerical scores",
        "🎯 Use document presets for scanned documents",
        "🎯 Use gentle presets for natural photos",
        "🎯 Start with quick tests before full processing",
        "🎯 Keep original images as backup"
    ]
    
    for practice in practices:
        print(f"   {practice}")
    
    print()

def create_sample_image():
    """Create a sample image for demonstration"""
    
    print("🎨 CREATING SAMPLE IMAGE")
    print("=" * 30)
    
    # Create a simple test image
    sample_image = np.random.randint(0, 256, (200, 200, 3), dtype=np.uint8)
    
    # Add some noise
    noise = np.random.normal(0, 25, sample_image.shape)
    noisy_image = np.clip(sample_image + noise, 0, 255).astype(np.uint8)
    
    # Convert to grayscale for processing
    gray_image = np.dot(noisy_image[...,:3], [0.2989, 0.5870, 0.1140])
    
    print("✅ Created sample noisy image (200x200)")
    print(f"📊 Sample image quality: {calculate_image_quality_score(gray_image):.1f}")
    print("💡 This demonstrates the library's denoising capabilities")
    print()
    
    return gray_image

def main():
    """Main demo function"""
    
    print("🎬 AI IMAGE ENHANCER DEMO")
    print("=" * 40)
    print("This demo shows all library features without requiring external images.")
    print()
    
    while True:
        print("Choose a demo option:")
        print("1. Show all presets")
        print("2. Show configuration options")
        print("3. Demonstrate custom configuration")
        print("4. Show supported formats")
        print("5. Demonstrate batch processing")
        print("6. Show performance tips")
        print("7. Show best practices")
        print("8. Create sample image")
        print("9. Exit")
        
        choice = input("\nEnter your choice (1-9): ").strip()
        
        print()
        
        if choice == "1":
            show_all_presets()
        elif choice == "2":
            show_configuration_options()
        elif choice == "3":
            demonstrate_custom_config()
        elif choice == "4":
            show_supported_formats()
        elif choice == "5":
            demonstrate_batch_processing()
        elif choice == "6":
            show_performance_tips()
        elif choice == "7":
            show_best_practices()
        elif choice == "8":
            create_sample_image()
        elif choice == "9":
            print("👋 Thanks for checking out the AI Image Enhancer!")
            break
        else:
            print("❌ Invalid choice. Please try again.")
        
        print()

if __name__ == "__main__":
    main() 