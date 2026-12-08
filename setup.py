with open("nkululeko/constants.py", "r") as f:
    for line in f:
        if line.startswith("VERSION"):
            VERSION = line.split("=")[1].strip().strip("\"'")
            break

from setuptools import find_packages, setup

setup(
    name="nkululeko",
    version=VERSION,
    description="Machine learning audio prediction experiments based on templates",
    author="Felix Burkhardt",
    author_email="fxburk@gmail.com",
    url="https://github.com/felixbur/nkululeko",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "audeer>=1.0.0",
        "audformat>=1.3.1",
        "audinterface>=1.0.0",
        "audiofile>=1.0.0",
        "audiomentations==0.31.0",
        "audmetric>=1.0.0",
        "audonnx>=0.7.0",
        "confidence-intervals>=0.0.2",
        "datasets>=2.0.0",
        "imageio>=2.0.0",
        "matplotlib>=3.0.0",
        "numpy>=1.20.0",
        "opensmile>=2.0.0",
        "pandas>=1.0.0",
        "praat-parselmouth>=0.4.0",
        "scikit_learn>=1.0.0",
        "scipy>=1.0.0",
        "seaborn>=0.11.0",
        "sounddevice>=0.4.0",
        "transformers>=4.0.0",
        "umap-learn>=0.5.0",
        "xgboost>=1.0.0",
        "pylatex>=1.0.0",
    ],
    extras_require={
        "torch": [
            "torch>=1.0.0",
            "torchvision>=0.10.0",
            "torchaudio>=0.10.0",
        ],
        "torch-cpu": [
            "torch>=1.0.0",
            "torchvision>=0.10.0",
            "torchaudio>=0.10.0",
        ],
        "torch-nightly": [
            "torch",
            "torchvision",
            "torchaudio",
        ],
        "spotlight": [
            "renumics-spotlight>=1.6.13",
            "sliceguard>=0.0.35",
        ],
        "tensorflow": [
            "tensorflow>=2.0.0",
            "tensorflow_hub>=0.12.0",
        ],
        "shap": [
            # Only imported lazily inside FeatureAnalyser.analyse_shap()
            # (EXPL.shap = True) - kept out of install_requires so a plain
            # install on Python <3.11 isn't blocked by shap's own Python
            # floor. shap==0.50.0's metadata is also broken for
            # python_full_version >= '3.14' and sys_platform == 'darwin'.
            "shap>=0.51.0 ; python_version >= '3.11'",
        ],
        "autostudy": [
            # Only needed by nkululeko.autostudy (study form, JSON Schema, YAML).
            "pydantic>=2.0",
            "jsonschema>=4.0",
            "pyyaml>=6.0",
        ],
        "all": [
            "torch>=1.0.0",
            "torchvision>=0.10.0",
            "torchaudio>=0.10.0",
            "renumics-spotlight>=0.1.0",
            "sliceguard>=0.1.0",
            "tensorflow>=2.0.0",
            "tensorflow_hub>=0.12.0",
            "shap>=0.51.0 ; python_version >= '3.11'",
            "imbalanced-learn",
            "cylimiter>=0.0.1",
            "audtorch>=0.0.1",
            "splitutils>=0.0.1",
        ],
    },
    entry_points={
        "console_scripts": [
            "nkululeko.explore=nkululeko.explore:main",
            "nkululeko.nkululeko=nkululeko.nkululeko:main",
            "nkululeko.train=nkululeko.train:main",
            "nkululeko.augment=nkululeko.augment:main",
            "nkululeko.export=nkululeko.export:main",
            "nkululeko.predict=nkululeko.predict:main",
            "nkululeko.resample=nkululeko.resample:main",
            "nkululeko.segment=nkululeko.segment:main",
            "nkululeko.ensemble=nkululeko.ensemble:main",
            "nkululeko.avqi=nkululeko.avqi:main",
        ],
    },
)
