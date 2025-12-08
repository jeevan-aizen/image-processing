#!/usr/bin/env python3
"""
Convert PNG images to JPEG format for better compatibility
"""

import cv2
import numpy as np
from PIL import Image
import os

def convert_png_to_jpeg(png_path, jpeg_path, quality=95):
    """Convert PNG to JPEG with high quality"""
    try:
        # Open with PIL
        img = Image.open(png_path)
        
        # Convert RGBA to RGB if needed
        if img.mode in ('RGBA', 'LA', 'P'):
            # Create white background
            background = Image.new('RGB', img.size, (255, 255, 255))
            if img.mode == 'P':
                img = img.convert('RGBA')
            background.paste(img, mask=img.split()[-1] if img.mode == 'RGBA' else None)
            img = background
        
        # Save as JPEG
        img.save(jpeg_path, 'JPEG', quality=quality, optimize=True)
        print(f"✅ Converted: {os.path.basename(png_path)} → {os.path.basename(jpeg_path)}")
        return True
        
    except Exception as e:
        print(f"❌ Failed to convert {png_path}: {e}")
        return False

def main():
    print("🔄 CONVERTING PNG TO JPEG")
    print("=" * 50)
    
    demo_dir = "/root/jeevan/ai_enhancer_testing/simple_demo"
    
    if not os.path.exists(demo_dir):
        print(f"❌ Directory not found: {demo_dir}")
        return
    
    # Find all PNG files
    png_files = [f for f in os.listdir(demo_dir) if f.endswith('.png')]
    
    if not png_files:
        print("❌ No PNG files found")
        return
    
    print(f"Found {len(png_files)} PNG files to convert:")
    print()
    
    success_count = 0
    for png_file in sorted(png_files):
        png_path = os.path.join(demo_dir, png_file)
        jpeg_file = png_file.replace('.png', '.jpg')
        jpeg_path = os.path.join(demo_dir, jpeg_file)
        
        if convert_png_to_jpeg(png_path, jpeg_path):
            success_count += 1
    
    print()
    print("=" * 50)
    print(f"✅ {success_count}/{len(png_files)} files converted successfully")
    
    if success_count == len(png_files):
        print("🎉 ALL FILES CONVERTED TO JPEG!")
        print("Try downloading the .jpg files - they should work better!")

if __name__ == "__main__":
    main() 