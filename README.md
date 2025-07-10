# AI Image Enhancer 🚀

**World-Class Scanned Document Enhancement Library**

Transform noisy, poor-quality scanned documents into clear, readable images. Solving worldwide document processing challenges with intelligent algorithms designed for noise reduction and text clarity improvement.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![PyPI version](https://badge.fury.io/py/ai-image-enhancer.svg)](https://badge.fury.io/py/ai-image-enhancer)

## 🚀 Quick Navigation

- [🧪 **Test Scripts**](#-test-scripts-recommended-for-new-users) - Start here for easy testing!
- [⚡ Quick Start](#-quick-start) - Basic installation and usage
- [⚠️ Important Notes](#-important-notes) - Color processing & visual quality info
- [🎨 Code Examples](#-code-examples) - Programming examples
- [🔧 Real-ESRGAN Setup](#-real-esrgan-setup) - GPU acceleration
- [🛠️ Development](#-development) - Contributing and testing

## 🌍 Worldwide Impact

**Solving Global Document Processing Challenges:**
- ✅ **Noise Reduction**: Advanced algorithms remove noise while preserving text quality
- ✅ **Text Clarity**: Intelligent enhancement improves readability for billions of documents
- ✅ **OCR Performance**: Optimized preprocessing for better digital text extraction
- ✅ **Consistent Results**: Reliable processing across different document types and qualities

## ✨ Core Features

### 🧠 Intelligent Scanned Document Enhancement
- **Text-Aware Processing**: Gradient-based text detection with selective enhancement
- **Advanced Noise Reduction**: Multi-stage denoising with edge preservation
- **Adaptive Optimization**: Automatic parameter adjustment based on document characteristics
- **OCR Optimization**: Specialized preprocessing for maximum text recognition accuracy

### 🔥 AI-Powered Technology
- **Real-ESRGAN Integration**: State-of-the-art AI upscaling when needed
- **GPU Acceleration**: Optimized for CUDA with intelligent memory management
- **Smart Processing**: Intelligent pipeline that outputs ONE superior enhanced image

### 🎯 Primary Use Cases
- **Business Documents**: Invoices, contracts, receipts, forms
- **Educational Materials**: Scanned textbooks, handwritten notes, research papers
- **Government Records**: Official documents, certificates, archived materials
- **Healthcare**: Medical records, prescriptions, patient forms
- **Legal Documents**: Court records, legal contracts, evidence documentation

## 🚀 Quick Start

### Installation

```bash
# Install the world-class document enhancement library
pip install ai-image-enhancer

# With GPU support (recommended for faster processing)
pip install ai-image-enhancer[gpu]
```

### 🌟 Intelligent Document Enhancement (Recommended)

Transform noisy scanned documents into clear, readable images:

```python
from ai_image_enhancer import AIImageEnhancer, PresetConfigs

# Initialize with intelligent scanned document enhancement
enhancer = AIImageEnhancer(PresetConfigs.scanned_document_intelligent())

# Transform your document: INPUT (noisy scan) → OUTPUT (clear, enhanced image)
enhanced_image = enhancer.enhance_image_from_path('noisy_document.pdf')

# Save the superior result
enhancer.save_enhanced_image(enhanced_image, 'clear_document.png')
```

**Result: ONE enhanced image that's clearly superior to the original**

### 🧪 New User? Try Our Test Scripts!

For the easiest way to test the library with your images:

```bash
# Navigate to comprehensive test scripts
cd test_scripts
python test_general_purpose.py  # Test all features
# or
python quick_start.py          # Minimal setup
```

See the **Test Scripts** section below for all available options.

### 🎯 Specialized Approaches

```python
from ai_image_enhancer import PresetConfigs, AIImageEnhancer

# For documents with heavy noise
noise_reducer = AIImageEnhancer(PresetConfigs.scanned_document_noise_reduction())
enhanced = noise_reducer.enhance_image_from_path('very_noisy_document.jpg')

# For maximum text clarity
text_enhancer = AIImageEnhancer(PresetConfigs.scanned_document_text_clarity())
enhanced = text_enhancer.enhance_image_from_path('blurry_text_document.png')

# For batch processing
results = enhancer.batch_enhance('input_folder', 'output_folder')
```

### ⚡ One-Liner Enhancement

```python
from ai_image_enhancer import quick_enhance

# Simple one-line enhancement
success = quick_enhance('noisy_scan.jpg', 'enhanced_document.png')
```

## 📖 Detailed Usage

### Configuration Options

```python
from ai_image_enhancer import EnhancementConfig, UpscaleMethod, BinarizationMethod

config = EnhancementConfig(
    # Upscaling options
    upscale_method=UpscaleMethod.REALESRGAN,  # REALESRGAN, LANCZOS, BICUBIC
    upscale_factor=4,  # 1, 2, 3, 4, 6, 8
    
    # Processing steps
    enable_denoising=True,
    enable_contrast_enhancement=True,
    enable_gamma_correction=True,
    enable_binarization=True,
    
    # Advanced parameters
    gamma_value=1.2,
    clahe_clip_limit=3.0,
    clahe_tile_grid_size=(8, 8),
    denoise_h=10,
    
    # Binarization methods
    binarization_methods=[
        BinarizationMethod.ADAPTIVE_GAUSSIAN,
        BinarizationMethod.OTSU
    ],
    
    # Real-ESRGAN settings
    realesrgan_model_path='path/to/model.pth',
    realesrgan_tile_size=128,
    gpu_memory_fraction=0.8
)
```

### Working with Multiple Variants

```python
# Get all binarization variants
variants = enhancer.enhance_image_from_path('input.jpg', return_all_variants=True)

# Save each variant
for i, variant in enumerate(variants):
    enhancer.save_enhanced_image(variant, f'output_variant_{i+1}.jpg')

# Create comparison grid
from ai_image_enhancer import create_image_grid
grid = create_image_grid(variants, grid_size=(2, 2))
```

### Utility Functions

```python
from ai_image_enhancer import (
    load_image, save_image, resize_image, 
    calculate_image_quality_score, detect_text_regions
)

# Load and analyze image
image = load_image('input.jpg')
quality_score = calculate_image_quality_score(image)
text_regions = detect_text_regions(image)

# Resize with aspect ratio preservation
resized = resize_image(image, target_size=(800, 600), maintain_aspect_ratio=True)
```

## 🖥️ Command Line Interface

The library includes a powerful CLI tool:

```bash
# Basic usage
ai-enhance input.jpg output.jpg

# Custom upscaling
ai-enhance input.jpg output.jpg --upscale 2

# Disable AI upscaling
ai-enhance input.jpg output.jpg --no-ai --method lanczos

# Skip specific processing steps
ai-enhance input.jpg output.jpg --no-binarization --no-denoise

# Batch processing
ai-enhance --batch input_folder output_folder

# Save all variants
ai-enhance input.jpg output.jpg --all-variants

# Advanced options
ai-enhance input.jpg output.jpg \
    --model-path /path/to/realesrgan.pth \
    --tile-size 256 \
    --gpu-memory 0.9 \
    --gamma 1.5
```

## 📋 Requirements

### Core Dependencies
- Python 3.8+
- NumPy >= 1.21.0
- OpenCV >= 4.5.0
- Pillow >= 8.3.0
- SciPy >= 1.7.0

### Optional GPU Dependencies
- PyTorch >= 1.9.0
- torchvision >= 0.10.0
- basicsr >= 1.4.0
- facexlib >= 0.2.5
- realesrgan >= 0.2.5

## 🔧 Real-ESRGAN Setup

### Download Pre-trained Models

```bash
# Download Real-ESRGAN model
wget https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
```

### Model Configuration

```python
config = EnhancementConfig(
    upscale_method=UpscaleMethod.REALESRGAN,
    realesrgan_model_path='path/to/RealESRGAN_x4plus.pth',
    realesrgan_tile_size=128,  # Smaller for limited GPU memory
    gpu_memory_fraction=0.8    # Adjust based on GPU memory
)
```

## 🧪 Test Scripts (Recommended for New Users)

**Get started quickly with our comprehensive test scripts!**

We've created easy-to-use test scripts for different image types. Simply change the image path and run:

```bash
# Navigate to test scripts
cd test_scripts

# Test scanned documents
python test_scanned_documents.py

# Test human photos
python test_human_photos.py

# Test color images (with grayscale conversion info)
python test_color_images.py

# Test all features comprehensively
python test_general_purpose.py

# Quick start (minimal setup)
python quick_start.py
```

### 📁 Available Test Scripts

| Script | Purpose | Best For |
|--------|---------|----------|
| `test_scanned_documents.py` | Document enhancement | PDFs, invoices, forms |
| `test_human_photos.py` | Portrait enhancement | Family photos, headshots |
| `test_color_images.py` | Color image testing | Any color photos |
| `test_general_purpose.py` | All features demo | Complete evaluation |
| `quick_start.py` | Minimal test | First-time users |
| `demo.py` | Interactive demo | Learning features |

**Each script includes:**
- ✅ Interactive menus
- ✅ Multiple preset testing
- ✅ Quality scoring and analysis
- ✅ Detailed reporting
- ✅ Performance benchmarks

See `test_scripts/README.md` for detailed usage instructions.

## ⚠️ Important Notes

### Color Image Processing
- **This library converts color images to grayscale** during processing
- **Primary focus**: Document enhancement (PDFs, scanned documents, text)
- **For color photo enhancement**: Use specialized photo editing tools
- **Best results**: Scanned documents, invoices, forms, handwritten notes

### Visual Quality vs. Numerical Scores
- **Gentle presets** often look more natural visually
- **Higher numerical scores** don't always mean better visual quality
- **Test multiple presets** to find the best for your specific use case

## 🎨 Code Examples

### Document Enhancement for OCR

```python
from ai_image_enhancer import AIImageEnhancer, EnhancementConfig

# Optimized for text documents
config = EnhancementConfig(
    upscale_factor=4,
    enable_denoising=True,
    enable_contrast_enhancement=True,
    enable_binarization=True,
    gamma_value=1.3  # Slightly higher for text clarity
)

enhancer = AIImageEnhancer(config)
enhanced = enhancer.enhance_image_from_path('document.jpg')
enhancer.save_enhanced_image(enhanced, 'document_enhanced.jpg')
```

### Photo Restoration

```python
# Optimized for photo restoration
config = EnhancementConfig(
    upscale_factor=4,
    enable_denoising=True,
    enable_contrast_enhancement=True,
    enable_gamma_correction=True,
    enable_binarization=False,  # Skip binarization for photos
    gamma_value=1.1
)

enhancer = AIImageEnhancer(config)
enhanced = enhancer.enhance_image_from_path('old_photo.jpg')
```

### Batch Processing Pipeline

```python
import os
from ai_image_enhancer import AIImageEnhancer

# Process all images in a directory
enhancer = AIImageEnhancer()
results = enhancer.batch_enhance(
    input_dir='input_images',
    output_dir='enhanced_images',
    file_extensions=['jpg', 'png', 'bmp']
)

# Check results
for filename, success in results.items():
    status = "✓" if success else "✗"
    print(f"{status} {filename}")
```

## 🔍 Quality Assessment

```python
from ai_image_enhancer import calculate_image_quality_score, get_image_info

# Assess image quality
original = load_image('input.jpg')
enhanced = enhancer.enhance_image(original)

original_score = calculate_image_quality_score(original)
enhanced_score = calculate_image_quality_score(enhanced)

print(f"Original quality: {original_score:.1f}")
print(f"Enhanced quality: {enhanced_score:.1f}")
print(f"Improvement: {enhanced_score - original_score:.1f}")

# Get detailed image information
info = get_image_info(enhanced)
print(f"Image info: {info}")
```

## 🚀 Performance Tips

### GPU Memory Optimization

```python
# For limited GPU memory
config = EnhancementConfig(
    realesrgan_tile_size=64,     # Smaller tiles
    gpu_memory_fraction=0.6,     # Use less GPU memory
    upscale_factor=2             # Lower upscaling factor
)
```

### CPU-Only Processing

```python
# Force CPU processing
config = EnhancementConfig(
    upscale_method=UpscaleMethod.LANCZOS,  # Use traditional upscaling
    force_gpu=False
)
```

### Batch Processing Optimization

```python
# Process large batches efficiently
enhancer = AIImageEnhancer()

# Process in chunks for memory efficiency
input_files = os.listdir('input_dir')
chunk_size = 10

for i in range(0, len(input_files), chunk_size):
    chunk = input_files[i:i+chunk_size]
    # Process chunk...
```

## 🛠️ Development

### Setup Development Environment

```bash
git clone https://github.com/yourusername/ai-image-enhancer.git
cd ai-image-enhancer
pip install -e ".[dev]"
```

### Running Tests

```bash
# Run unit tests
pytest tests/

# Test with your own images using our test scripts
cd test_scripts
python test_general_purpose.py
```

### Code Formatting

```bash
black ai_image_enhancer/
isort ai_image_enhancer/
flake8 ai_image_enhancer/
```

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📮 Support

- **Issues**: [GitHub Issues](https://github.com/yourusername/ai-image-enhancer/issues)
- **Documentation**: [ReadTheDocs](https://ai-image-enhancer.readthedocs.io/)
- **Email**: support@ai-image-enhancer.com

## 🙏 Acknowledgments

- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) for the amazing AI upscaling technology
- [OpenCV](https://opencv.org/) for computer vision algorithms
- [PyTorch](https://pytorch.org/) for deep learning framework
- All contributors and users of this library

## 📊 Benchmarks

| Method | Speed | Quality | Memory Usage |
|--------|-------|---------|--------------|
| Real-ESRGAN 4x | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐ |
| Lanczos 4x | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| Bicubic 4x | ⭐⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐⭐⭐ |

---

**Made with ❤️ for the computer vision community** 