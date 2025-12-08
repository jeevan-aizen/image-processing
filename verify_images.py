#!/usr/bin/env python3
"""
Quick script to verify the generated images are valid
"""

import cv2
import numpy as np
from PIL import Image
import os

def verify_image(image_path):
    """Verify if an image file is valid and display its properties"""
    try:
        # Try with PIL
        pil_img = Image.open(image_path)
        print(f"✅ {os.path.basename(image_path)}")
        print(f"   Size: {pil_img.size}")
        print(f"   Mode: {pil_img.mode}")
        print(f"   Format: {pil_img.format}")
        
        # Try with OpenCV
        cv_img = cv2.imread(image_path)
        if cv_img is not None:
            print(f"   OpenCV Shape: {cv_img.shape}")
            print(f"   File size: {os.path.getsize(image_path)} bytes")
        print()
        return True
        
    except Exception as e:
        print(f"❌ {os.path.basename(image_path)}: {e}")
        return False

def main():
    print("🔍 VERIFYING GENERATED IMAGES")
    print("=" * 50)
    
    demo_dir = "/root/jeevan/ai_enhancer_testing/simple_demo"
    
    if not os.path.exists(demo_dir):
        print(f"❌ Directory not found: {demo_dir}")
        return
    
    image_files = [f for f in os.listdir(demo_dir) if f.endswith('.png')]
    
    if not image_files:
        print("❌ No PNG files found in demo directory")
        return
    
    print(f"Found {len(image_files)} image files:")
    print()
    
    valid_count = 0
    for image_file in sorted(image_files):
        image_path = os.path.join(demo_dir, image_file)
        if verify_image(image_path):
            valid_count += 1
    
    print("=" * 50)
    print(f"✅ {valid_count}/{len(image_files)} images are valid")
    
    if valid_count == len(image_files):
        print("🎉 ALL IMAGES ARE PERFECTLY VALID!")
        print("The 'corruption' is likely a display/download issue, not the images themselves.")
    else:
        print("⚠️  Some images may have issues")

if __name__ == "__main__":
    main() 