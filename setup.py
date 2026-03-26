from setuptools import setup, find_packages

setup(
    name="mlx-whisper-fast",
    version="0.1.0",
    description="Fast batched Whisper transcription on Apple Silicon with VAD and speaker diarization",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    author="Ilyas Mukiev",
    url="https://github.com/ilyasmukiev/mlx-whisper-fast",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "mlx>=0.5.0",
        "numpy",
        "tqdm",
        "huggingface_hub",
        "tiktoken",
    ],
    extras_require={
        "vad": ["onnxruntime"],
        "diarize": ["diarize"],
        "diarize-speechbrain": ["speechbrain", "scikit-learn"],
        "all": ["onnxruntime", "diarize"],
    },
    entry_points={
        "console_scripts": [
            "mlx-whisper-fast=mlx_whisper.cli:main",
        ],
    },
    license="MIT",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: MacOS",
        "Topic :: Multimedia :: Sound/Audio :: Speech",
    ],
)
