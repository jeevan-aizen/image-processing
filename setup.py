#!/usr/bin/env python3
"""
Setup script for AI Image Enhancer library
"""

from setuptools import setup, find_packages
import os

# Read the README file
def read_readme():
    readme_path = os.path.join(os.path.dirname(__file__), 'README.md')
    if os.path.exists(readme_path):
        with open(readme_path, 'r', encoding='utf-8') as f:
            return f.read()
    return "AI Image Enhancer - Advanced image preprocessing library"

# Read requirements
def read_requirements():
    requirements_path = os.path.join(os.path.dirname(__file__), 'requirements.txt')
    if os.path.exists(requirements_path):
        with open(requirements_path, 'r', encoding='utf-8') as f:
            return [line.strip() for line in f if line.strip() and not line.startswith('#')]
    return []

setup(
    name="ai-image-enhancer",
    version="1.0.0",
    author="AI Image Enhancer Team",
    author_email="support@ai-image-enhancer.com",
    description="Advanced AI-powered image enhancement library with Real-ESRGAN and traditional processing",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/ai-image-enhancer",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Image Processing",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "Topic :: Multimedia :: Graphics :: Graphics Conversion",
    ],
    python_requires=">=3.8",
    install_requires=read_requirements(),
    extras_require={
        "gpu": [
            "torch>=1.9.0",
            "torchvision>=0.10.0",
            "basicsr>=1.4.0",
            "facexlib>=0.2.5",
            "gfpgan>=1.3.0",
            "realesrgan>=0.2.5",
        ],
        "dev": [
            "pytest>=6.0",
            "pytest-cov>=2.0",
            "black>=22.0",
            "flake8>=4.0",
            "isort>=5.0",
            "mypy>=0.910",
        ],
        "docs": [
            "sphinx>=4.0",
            "sphinx-rtd-theme>=1.0",
            "myst-parser>=0.15",
        ],
    },
    entry_points={
        "console_scripts": [
            "ai-enhance=ai_image_enhancer.cli:main",
        ],
    },
    package_data={
        "ai_image_enhancer": [
            "*.md",
            "*.txt",
            "*.yml",
            "*.yaml",
        ],
    },
    include_package_data=True,
    zip_safe=False,
    keywords=[
        "image-processing",
        "ai",
        "upscaling",
        "enhancement",
        "realesrgan",
        "computer-vision",
        "opencv",
        "preprocessing",
        "denoising",
        "super-resolution",
    ],
    project_urls={
        "Bug Reports": "https://github.com/yourusername/ai-image-enhancer/issues",
        "Source": "https://github.com/yourusername/ai-image-enhancer",
        "Documentation": "https://ai-image-enhancer.readthedocs.io/",
        "Changelog": "https://github.com/yourusername/ai-image-enhancer/blob/main/CHANGELOG.md",
    },
) 