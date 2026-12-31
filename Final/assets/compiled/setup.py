import os, subprocess, sys, sysconfig, tempfile, shutil
import pybind11

CUDA  = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4"
pyver = f"python{sys.version_info.major}{sys.version_info.minor}"
build = tempfile.mkdtemp(prefix="mytensor_")
out   = os.path.join(build, "mytensor.pyd")

try:
    subprocess.check_call([
        os.path.join(CUDA, "bin", "nvcc.exe"),
        "-shared", "-o", out,
        "src/pybind.cpp", "src/convolution_layers.cu",
        "-O2", "-std=c++17",
        "-gencode=arch=compute_120,code=sm_120",
        "-Xcompiler", "/MD", "-Xcompiler", "/EHsc", "-Xcompiler", "/utf-8",
        "-I", sysconfig.get_paths()["include"],
        "-I", pybind11.get_include(),
        "-I", "src",
        "-I", os.path.join(CUDA, "include"),
        "-L", os.path.join(CUDA, "lib", "x64"), "-lcudart", "-lcublas",
        "-L", os.path.join(sys.base_prefix, "libs"), f"-l{pyver}",
    ])
    shutil.copy2(out, "mytensor.pyd")
    print("Built mytensor.pyd")
finally:
    shutil.rmtree(build, ignore_errors=True)