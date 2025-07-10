# 🧪 Test Scripts for AI Image Enhancer

This folder contains comprehensive test scripts for different types of images and use cases. Each script is designed to be easy to use and modify.

## 📁 Available Test Scripts

### 1. **`test_scanned_documents.py`** 📄
Test script for scanned documents, invoices, receipts, forms, and contracts.

**Features:**
- Tests 6 document-specific presets
- Intelligent, clean, text-focused, OCR-optimized, aggressive, and edge-preserving modes
- Quality scoring and performance analysis
- Comprehensive reporting

**Best for:** PDF documents, invoices, receipts, forms, handwritten notes

### 2. **`test_human_photos.py`** 👤
Test script for human photos, portraits, and people images.

**Features:**
- Tests 5 human-photo presets
- Gentle, portrait, skin-friendly, standard, and high-quality modes
- Visual quality notes (gentle often looks most natural)
- Image analysis

**Best for:** Family photos, portraits, professional headshots

### 3. **`test_color_images.py`** 🎨
Test script for color images with important warnings about grayscale conversion.

**Features:**
- Tests 5 color-focused presets
- Color analysis before enhancement
- Detailed explanation of grayscale conversion
- Recommendations for color photo alternatives

**Important:** This library converts color images to grayscale during processing.

### 4. **`test_general_purpose.py`** 🎯
Comprehensive test script demonstrating all library capabilities.

**Features:**
- Tests all 15+ available presets
- Categorized results (General, Portrait, Document)
- Performance benchmarking
- Efficiency analysis
- Comprehensive reporting

**Best for:** Complete library evaluation and comparison

## 🚀 How to Use

### Quick Start
1. **Choose your test script** based on your image type
2. **Edit the script** and change the `IMAGE_PATH` variable:
   ```python
   IMAGE_PATH = "/path/to/your/image.png"  # Change this line
   ```
3. **Run the script:**
   ```bash
   python test_scanned_documents.py
   # or
   python test_human_photos.py
   # or
   python test_color_images.py
   # or
   python test_general_purpose.py
   ```

### Interactive Mode
Each script offers interactive choices:
- **Option 1:** Full test with all presets
- **Option 2:** Quick test with recommended preset
- **Option 3:** Show preset information
- **Option 4:** Analyze image properties
- **Option 5:** Additional features (varies by script)

## 📊 Understanding Results

### Quality Scores
- **Numerical scores** show mathematical improvement
- **Visual quality** may differ from numerical scores
- **Gentle presets** often look more natural despite lower scores

### Performance Metrics
- **Processing time** varies by preset complexity
- **Improvement percentage** compares before/after quality
- **Efficiency** measures improvement per second

### Output Files
Each test creates:
- `1_original.png` - Your original image
- `2_enhanced_[preset].png` - Enhanced versions
- `enhancement_report.txt` - Detailed analysis report

## 🎛️ Preset Categories

### 🖼️ General Enhancement
- **gentle** - Natural-looking enhancement
- **standard** - Balanced enhancement
- **high_quality** - Professional-grade enhancement
- **vivid** - High contrast enhancement
- **natural** - Realistic enhancement

### 👤 Portrait Enhancement
- **portrait** - Professional portrait optimization
- **skin_friendly** - Skin texture preservation

### 📄 Document Enhancement
- **doc_intelligent** - Smart document enhancement
- **doc_clean** - Clean backgrounds and text
- **doc_text_focus** - Text clarity optimization
- **doc_ocr_optimized** - OCR preprocessing
- **doc_aggressive** - Heavy enhancement for poor quality
- **doc_edge_preserving** - Font quality preservation
- **handwritten** - Handwritten document optimization

## ⚠️ Important Notes

### Color Images
- **All color images are converted to grayscale** during processing
- This is by design - the library focuses on document enhancement
- For color photo enhancement, use specialized photo editing tools

### Best Practices
1. **Start with gentle presets** for natural-looking results
2. **Use document presets** for scanned documents and PDFs
3. **Test multiple presets** to find the best for your specific image
4. **Check visual quality** not just numerical scores

### Common Issues
- **File not found:** Update the `IMAGE_PATH` variable
- **Import errors:** Ensure the library is installed properly
- **Memory issues:** Large images may require more RAM

## 💡 Recommendations by Image Type

| Image Type | Recommended Script | Best Presets |
|------------|-------------------|--------------|
| Scanned Documents | `test_scanned_documents.py` | doc_intelligent, doc_clean |
| Human Photos | `test_human_photos.py` | gentle, portrait, skin_friendly |
| Color Images | `test_color_images.py` | gentle, natural |
| Mixed/Unknown | `test_general_purpose.py` | Run full test |

## 🔧 Customization

### Modify Presets
You can easily modify which presets to test by editing the `PRESETS` dictionary in each script.

### Add Custom Presets
```python
"custom_preset": {
    "config": your_custom_config,
    "description": "Your custom description",
    "best_for": "Your use case"
}
```

### Change Output Directory
```python
OUTPUT_DIR = "your_custom_output_folder"
```

## 📈 Performance Tips

1. **Use quick test** for fast evaluation
2. **Start with recommended presets** for your image type
3. **Monitor processing time** for batch operations
4. **Check efficiency scores** for optimal preset selection

## 🆘 Troubleshooting

### Common Solutions
- **Path issues:** Use absolute paths or ensure relative paths are correct
- **Permission errors:** Check file/folder permissions
- **Memory errors:** Use smaller images or close other applications
- **Import errors:** Reinstall the library or check Python environment

---

**Happy enhancing!** 🎉

Choose the script that matches your image type and start testing. Each script provides detailed feedback and recommendations to help you get the best results. 