from setuptools import setup, find_packages
from torch.utils.cpp_extension import CUDAExtension, BuildExtension

setup(
    name='ckfa_kernels',
    version='1.0.0',
    ext_modules=[
        CUDAExtension(
            name='ckfa_kernels',
            sources=['cuda/ckfa_kernels.cu'],
            extra_compile_args={
                'cxx':  ['-O3'],
                'nvcc': ['-O3', '--use_fast_math', '-arch=sm_75'],
            },
        )
    ],
    cmdclass={'build_ext': BuildExtension},
)
