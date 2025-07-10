#!/usr/bin/env python3
"""
⚡ QUICK START TEST SCRIPT
Super simple script to test the AI Image Enhancer with your image.

Just change the IMAGE_PATH and run!
"""

import os
import sys
import time

# Add the library to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from ai_image_enhancer import AIImageEnhancer, PresetConfigs

# ==========================================
# 🎯 CHANGE THIS PATH TO YOUR IMAGE
# ==========================================
IMAGE_PATH = "/path/to/your/image.png"  # <-- CHANGE THIS!

def quick_test():
    """Super quick test with gentle preset"""
    
    print("⚡ QUICK START TEST")
    print("=" * 30)
    print(f"📁 Input: {IMAGE_PATH}")
    
    # Check if image exists
    if not os.path.exists(IMAGE_PATH):
        print("❌ Image not found!")
        print("💡 Please change IMAGE_PATH in this script")
        return False
    
    try:
        # Create enhancer with gentle preset (best for most images)
        enhancer = AIImageEnhancer(PresetConfigs.gentle_enhancement())
        
        print("🔄 Enhancing image...")
        start_time = time.time()
        
        # Enhance image
        enhanced_image = enhancer.enhance_image_from_path(IMAGE_PATH)
        
        processing_time = time.time() - start_time
        
        # Save result
        output_path = "enhanced_image.png"
        enhancer.save_enhanced_image(enhanced_image, output_path)
        
        print(f"✅ Enhanced image saved: {output_path}")
        print(f"⏱️  Processing time: {processing_time:.2f}s")
        print("🎉 Done!")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

if __name__ == "__main__":
    if IMAGE_PATH == "/path/to/your/image.png":
        print("👋 Welcome to AI Image Enhancer!")
        print("Please edit this script and change IMAGE_PATH to your image file.")
        print("Then run: python quick_start.py")
    else:
        quick_test() 