from typing import Callable, Optional

from . import operators
from .tensor import Tensor
from .tensor_data import (
    shape_broadcast,
)
from .tensor_ops import MapProto, TensorOps
import os
import ctypes
import numpy as np
import pycuda.gpuarray as gpuarray
import pycuda.driver as drv
from pycuda.compiler import SourceModule
import pycuda.autoinit

# 加载 CUDA 共享库。
try:
    lib = ctypes.CDLL("minitorch/cuda_kernels/combine.so")
except:
    print("cuda kernels not implemented: combine.so not found")

datatype = np.float32

# 把 Python 算子映射为 CUDA 后端使用的函数编号。
fn_map = {
  operators.add: 1,
  operators.mul: 2,
  operators.id: 3,
  operators.neg: 4,
  operators.lt: 5,
  operators.eq: 6,
  operators.sigmoid: 7,
  operators.relu: 8,
  operators.relu_back: 9,
  operators.log: 10,
  operators.log_back: 11,
  operators.exp: 12,
  operators.inv: 13,
  operators.inv_back: 14,
  operators.is_close: 15,
  operators.max: 16,
  operators.pow: 17, 
  operators.tanh: 18
}

THREADS_PER_BLOCK = 32

class CudaKernelOps(TensorOps):
    @staticmethod
    def map(fn: Callable[[float], float]) -> MapProto:
        "See `tensor_ops.py`"
        fn_id = fn_map[fn]

        def ret(a: Tensor, out: Optional[Tensor] = None) -> Tensor:
            if out is None:
                out = a.zeros(a.shape)

            # 声明 tensorMap 的参数类型。
            lib.tensorMap.argtypes = [
                np.ctypeslib.ndpointer(dtype=datatype, ndim=1, flags='C_CONTIGUOUS'),    # 输出张量的数据缓冲区
                np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),    # 输出张量的形状
                np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),    # 输出张量的步幅
                ctypes.c_int,                                                            # 输出张量的元素总数
                np.ctypeslib.ndpointer(dtype=datatype, ndim=1, flags='C_CONTIGUOUS'),    # 输入张量的数据缓冲区
                np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),    # 输入张量的形状
                np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),    # 输入张量的步幅
                ctypes.c_int,                                                            # 输入张量的元素总数
                ctypes.c_int,                                                            # 输入张量的维数
                ctypes.c_int,                                                            # CUDA 函数编号
            ]

            # 声明 tensorMap 的返回类型。
            lib.tensorMap.restype = None

            # 调用 CUDA 共享库中的 tensorMap。
            lib.tensorMap(
                out._tensor._storage,
                out._tensor._shape.astype(np.int32),
                out._tensor._strides.astype(np.int32),
                out.size,
                a._tensor._storage,
                a._tensor._shape.astype(np.int32),
                a._tensor._strides.astype(np.int32),
                a.size,
                len(a.shape),
                fn_id
            )
            return out

        return ret

    @staticmethod
    def zip(fn: Callable[[float, float], float]) -> Callable[[Tensor, Tensor], Tensor]:
        fn_id = fn_map[fn]

        def ret(a: Tensor, b: Tensor) -> Tensor:
            c_shape = shape_broadcast(a.shape, b.shape)
            out = a.zeros(c_shape)

            # 声明 tensorZip 的参数类型。
            lib.tensorZip.argtypes = [
                np.ctypeslib.ndpointer(dtype=datatype, ndim=1, flags='C_CONTIGUOUS'),   # 输出张量的数据缓冲区
                np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),    # 输出张量的形状
                np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),    # 输出张量的步幅
                ctypes.c_int,                                                            # 输出张量的元素总数
                ctypes.c_int,                                                            # 输出张量的维数
                np.ctypeslib.ndpointer(dtype=datatype, ndim=1, flags='C_CONTIGUOUS'),   # 输入张量 a 的数据缓冲区
                np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),    # 输入张量 a 的形状
                np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),    # 输入张量 a 的步幅
                ctypes.c_int,                                                            # 输入张量 a 的元素总数
                ctypes.c_int,                                                            # 输入张量 a 的维数
                np.ctypeslib.ndpointer(dtype=datatype, ndim=1, flags='C_CONTIGUOUS'),    # 输入张量 b 的数据缓冲区
                np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),    # 输入张量 b 的形状
                np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),    # 输入张量 b 的步幅
                ctypes.c_int,                                                            # 输入张量 b 的元素总数
                ctypes.c_int,                                                            # 输入张量 b 的维数
                ctypes.c_int,                                                            # CUDA 函数编号
            ]

            # 声明 tensorZip 的返回类型。
            lib.tensorZip.restype = None

            # BEGIN HW1_2
            # 1. 调用 CUDA 共享库中的 tensorZip。
            lib.tensorZip(
                out._tensor._storage,
                out._tensor.shape.astype(np.int32),
                out._tensor.strides.astype(np.int32),
                out._tensor.size,
                len(out._tensor.shape),
                a._tensor._storage,
                a._tensor.shape.astype(np.int32),
                a._tensor.strides.astype(np.int32),
                a._tensor.size,
                len(a._tensor.shape),
                b._tensor._storage,
                b._tensor.shape.astype(np.int32),
                b._tensor.strides.astype(np.int32),
                b._tensor.size,
                len(b._tensor.shape),
                fn_id
            )
            # END HW1_2
            return out

        return ret

    @staticmethod
    def reduce(
        fn: Callable[[float, float], float], reduce_value: float = 0.0
    ) -> Callable[[Tensor, int], Tensor]:
        fn_id = fn_map[fn]

        def ret(a: Tensor, dim: int) -> Tensor:
            out_shape = list(a.shape)
            out_shape[dim] = 1
            out = a.zeros(tuple(out_shape))

            # 声明 tensorReduce 的参数类型。
            lib.tensorReduce.argtypes = [
                np.ctypeslib.ndpointer(dtype=datatype, ndim=1, flags='C_CONTIGUOUS'),    # 输出张量的数据缓冲区
                np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),    # 输出张量的形状
                np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),    # 输出张量的步幅
                ctypes.c_int,                                                            # 输出张量的元素总数
                np.ctypeslib.ndpointer(dtype=datatype, ndim=1, flags='C_CONTIGUOUS'),    # 输入张量的数据缓冲区
                np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),    # 输入张量的形状
                np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),    # 输入张量的步幅
                ctypes.c_int,                                                            # 执行归约的维度
                ctypes.c_float,                                                          # 归约的初始值
                ctypes.c_int,                                                            # 输入张量的维数
                ctypes.c_int,                                                            # CUDA 函数编号
            ]

            # 声明 tensorReduce 的返回类型。
            lib.tensorReduce.restype = None

            # BEGIN HW1_3
            # 1. 调用 CUDA 共享库中的 tensorReduce。
            lib.tensorReduce(
                out._tensor._storage,
                out._tensor.shape.astype(np.int32),
                out._tensor.strides.astype(np.int32),
                out._tensor.size,
                a._tensor._storage,
                a._tensor.shape.astype(np.int32),
                a._tensor.strides.astype(np.int32),
                dim,
                reduce_value,
                len(a._tensor.shape),
                fn_id
            )
            # END HW1_3
            
            return out

        return ret

    @staticmethod
    def matrix_multiply(a: Tensor, b: Tensor) -> Tensor:
        both_2d = 0
        if len(a.shape) == 2:
            a = a.contiguous().view(1, a.shape[0], a.shape[1])
            both_2d += 1
        if len(b.shape) == 2:
            b = b.contiguous().view(1, b.shape[0], b.shape[1])
            both_2d += 1
        both_2d = both_2d == 2

        ls = list(shape_broadcast(a.shape[:-2], b.shape[:-2]))
        ls.append(a.shape[-2])
        ls.append(b.shape[-1])
        assert a.shape[-1] == b.shape[-2]
        out = a.zeros(tuple(ls))

        # 将多维批次合并为一个批次维度，例如 [64, 4, 32, 128] × [64, 4, 128, 32]。
        more_3d = False
        if len(out.shape) > 3:
            more_3d = True
            out = out.view(np.prod(out.shape[:-2]), out.shape[-2], out.shape[-1])
            nshape = out._tensor._shape
            nstrides = out._tensor._strides
        if len(a.shape) > 3:
            a = a.contiguous().view(np.prod(a.shape[:-2]), a.shape[-2], a.shape[-1])
        if len(b.shape) > 3:
            b = b.contiguous().view(np.prod(b.shape[:-2]), b.shape[-2], b.shape[-1])
        
        assert a.shape[0] == b.shape[0]
        assert a.shape[0] == out.shape[0]

        lib.MatrixMultiply.argtypes = [
            np.ctypeslib.ndpointer(dtype=datatype, ndim=1, flags='C_CONTIGUOUS'),   # 输出张量的数据缓冲区
            np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),     # 输出张量的形状
            np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),     # 输出张量的步幅
            np.ctypeslib.ndpointer(dtype=datatype, ndim=1, flags='C_CONTIGUOUS'),   # 输入张量 a 的数据缓冲区
            np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),     # 输入张量 a 的形状
            np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),     # 输入张量 a 的步幅
            np.ctypeslib.ndpointer(dtype=datatype, ndim=1, flags='C_CONTIGUOUS'),   # 输入张量 b 的数据缓冲区
            np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),     # 输入张量 b 的形状
            np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),     # 输入张量 b 的步幅
            ctypes.c_int,                                                             # 批次大小
            ctypes.c_int,                                                             # 输出矩阵的行数 m，对应 out_shape[1]
            ctypes.c_int                                                              # 输出矩阵的列数 p，对应 out_shape[2]
        ]

        # 声明 MatrixMultiply 的返回类型。
        lib.MatrixMultiply.restype = None

        assert len(out._tensor._shape) == 3, f"{len(out._tensor._shape)}"
        assert len(out._tensor._strides) == 3, f"{len(out._tensor._strides)}"
        assert len(a._tensor._shape) == 3
        assert len(a._tensor._strides) == 3
        assert len(b._tensor._shape) == 3
        assert len(b._tensor._strides) == 3

        # BEGIN HW1_4
        batch, m, p = out.shape
        lib.MatrixMultiply(
            out._tensor._storage,
            out._tensor._shape.astype(np.int32),
            out._tensor._strides.astype(np.int32),
            a._tensor._storage,
            a._tensor._shape.astype(np.int32),
            a._tensor._strides.astype(np.int32),
            b._tensor._storage,
            b._tensor._shape.astype(np.int32),
            b._tensor._strides.astype(np.int32),
            batch, m, p,
        )
        # END HW1_4
        
        # 如果为二维输入临时添加了批次维度，就去掉这一维。
        if both_2d:
            out = out.view(out.shape[1], out.shape[2])
        if more_3d:
            out = out.view(*ls)
        return out
