# AI Image Enhancer Examples

This directory contains example scripts demonstrating various use cases of the AI Image Enhancer library.

## Prerequisites

Make sure you have the library installed:

```bash
# Install the library
pip install -e .. 

# Or with GPU support
pip install -e ..[gpu]
```

## Examples

### 1. Basic Usage (`basic_usage.py`)

Simple example showing the most common use cases.

```bash
python basic_usage.py input.jpg output.jpg
```

**Features demonstrated:**
- Quick enhancement with one-liner
- Basic configuration setup
- Image information extraction
- Quality score calculation

### 2. Document Enhancement (`document_enhancement.py`)

Optimized for text documents, receipts, and forms.

```bash
# Normal processing
python document_enhancement.py document.jpg output_dir/

# Aggressive enhancement for poor quality documents
python document_enhancement.py document.jpg output_dir/ --aggressive

# Batch processing
python document_enhancement.py --batch documents/ output_dir/
```

**Features demonstrated:**
- Document-specific configurations
- Multiple binarization methods
- Text region detection
- Quality comparison
- Comparison grids
- Batch processing for documents

### 3. Batch Processing (`batch_processing.py`)

Demonstrates processing multiple images with different presets.

```bash
# Single preset
python batch_processing.py images/ output/ --preset balanced

# Test all presets
python batch_processing.py images/ output/ --all-presets

# Limit number of files
python batch_processing.py images/ output/ --preset quality --max-files 10
```

**Available presets:**
- `fast`: Quick processing with basic upscaling
- `balanced`: Good balance of quality and speed
- `quality`: High quality with all enhancements
- `document`: Optimized for text documents
- `photo`: Optimized for photographs

**Features demonstrated:**
- Preset configurations
- Batch processing with statistics
- Performance comparison
- JSON report generation
- Multiple output variants

## Running Examples

### Prerequisites

1. Install the library:
   ```bash
   cd /path/to/ai-image-enhancer
   pip install -e .
   ```

2. For GPU support:
   ```bash
   pip install -e .[gpu]
   ```

3. Download Real-ESRGAN model (optional but recommended):
   ```bash
   wget https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
   ```

### Test Images

Create a test directory with some sample images:
```bash
mkdir test_images
# Add some .jpg, .png, or other image files
```

### Running Examples

```bash
# Basic usage
python basic_usage.py test_images/sample.jpg output.jpg

# Document enhancement
python document_enhancement.py test_images/document.jpg enhanced_docs/

# Batch processing
python batch_processing.py test_images/ batch_output/ --preset balanced
```

## Configuration Tips

### For Documents
- Use higher gamma values (1.3-1.4)
- Enable all binarization methods
- Use smaller CLAHE tile sizes
- Higher denoising strength

### For Photos
- Lower gamma values (1.1-1.2)
- Disable binarization
- Moderate denoising
- Lower contrast enhancement

### For Speed
- Use Lanczos upscaling
- Disable some processing steps
- Lower upscale factors
- Reduce tile sizes

### For Quality
- Use Real-ESRGAN upscaling
- Enable all processing steps
- Higher upscale factors
- Multiple binarization methods

## Troubleshooting

### Common Issues

1. **Real-ESRGAN not working**:
   - Check GPU memory
   - Verify model path
   - Install GPU dependencies

2. **Out of memory errors**:
   - Reduce tile size
   - Lower upscale factor
   - Use CPU mode

3. **Slow processing**:
   - Use faster presets
   - Disable unnecessary steps
   - Process smaller images

### Performance Tips

- Use GPU acceleration when available
- Adjust tile sizes based on GPU memory
- Process images in batches
- Use appropriate presets for your use case

## Contributing

Feel free to add more examples or improve existing ones. Make sure to:

1. Add proper documentation
2. Include error handling
3. Provide command-line arguments
4. Add example usage in comments
5. Test with different image types

## Support

For issues with examples, please check:
- Library installation
- Dependencies
- Input image formats
- Output directory permissions 