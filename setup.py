from setuptools import setup

setup(
    name="flash_prefill",
    version="1.0.0+mars3.10.2.6",
    description=(
        "FlashPrefill: instantaneous pattern discovery and thresholding for "
        "ultra-fast long-context prefilling -- Mars X201 / HTHPCC port"
    ),
    long_description=(
        "Port of the FlashPrefill reference implementation (Triton kernels) "
        "to the Mars X201 GPU / HTHPCC (hpcc/mars) stack. Pure-Python + "
        "Triton package; no native extension, no cu-bridge build required."
    ),
    packages=["flash_prefill"],
    python_requires=">=3.10",
    install_requires=["torch", "triton"],
    classifiers=[
        "Operating System :: OS Independent",
        "Intended Audience :: Developers",
    ],
)