# 作业 1：CUDA 编程

这次作业的目标是为张量运算实现高性能的 CUDA 核函数，并把它们集成到 MiniTorch 框架中。你将用 CUDA C++ 实现底层算子，再通过 CUDA 后端把这些算子接到 Python。本次作业重点练习并行计算和 GPU 加速技术。

## 环境配置

起始代码位于 [llmsystem/llmsys_hw1.git](https://github.com/llmsystem/llmsys_hw1.git)。

完成本次作业需要一张 GPU。推荐使用 Google Colab，它类似 Jupyter Notebook，可以免费在 GPU 上运行代码。你也可以使用 AWS 额度或稍后开放申请的 PSC 账户，访问配备更高性能 GPU 的虚拟机。

请用下列任一命令检查 Python 版本。需要 Python 3.12 或更高版本。

```bash
python --version
python3 --version
```

建议为作业创建一个虚拟环境。这样可以单独安装作业依赖，避免影响系统中的其他环境。可以使用 venv 或 Anaconda。

如果选择 venv，可运行下面的命令创建并激活虚拟环境。

```bash
python -m venv venv
source venv/bin/activate
```

接着克隆起始代码仓库并安装依赖。如果使用 PSC，请先加载 CUDA 模块，再安装依赖。

```bash
git clone https://github.com/llmsystem/llmsys_hw1.git
cd llmsys_hw1
# If you are using PSC,
# please load the CUDA module before installing packages:
# module load cuda/12.6.0
python -m pip install -r requirements.txt
python -m pip install -Ue .
```

运行下面的命令，确认可以导入 MiniTorch。

```bash
python -c "import minitorch; print('Success: minitorch is installed correctly');" 2>/dev/null || echo "Error: Failed to import minitorch. Please check your installation."
```

创建一个目录，用来存放编译好的 CUDA 核函数。

```bash
mkdir minitorch/cuda_kernels
```

## 代码文件布局

```
minitorch/                  # MiniTorch 源码
    cuda_kernel_ops.py      # 将张量后端接到 CUDA 核函数
                              （随各题完成集成）
src/
    combine.cu              # CUDA 核函数的实现（第 1–4 题）
```

## 第 1 题：实现 Map 的 CUDA 核函数并集成（15 分）

实现逐元素 Map 操作的 CUDA 核函数，并将它集成到 MiniTorch 框架。Map 把同一个一元函数应用到输入张量的每个元素，得到形状相同的新张量。例如，对张量 `[1, 2, 3]` 应用 `f(x) = x²`，会得到 `[1, 4, 9]`。

**提示**：可以参考课程幻灯片里的 CUDA 示例和 [CUDA 加速示例](https://github.com/llmsystem/llmsys_code_examples/tree/main/cuda_acceleration_demo)。

需要填写的代码位于 `BEGIN HW1_1` 和 `END HW1_1` 之间。

在 `src/combine.cu` 中实现 Map 的 CUDA 核函数。它会将一个函数逐个应用到张量元素上。

```cpp
__global__ void mapKernel(scalar_t* out, ...){
    ...
}
```

### 提示

- 每个线程负责处理输出张量中的一个元素。
- 用线程在 Block 内的编号和 Block 的编号计算全局线程编号。
- 检查下标范围，避免越界读写内存。
- 对多维张量，考虑如何用步幅计算下标对应的存储位置。

### 数据布局和步幅

我们用步幅（stride）表示多维张量在内存里的布局。把二维矩阵存到一维数组时，常用**行优先**布局。假设每行有 `cols` 个元素，那么 `A[i, j] = Adata[i * cols + j]`。

用步幅表示时，公式是 `A[i, j] = Adata[i * strides[0] + j * strides[1]]`。下面两种写法都访问第 1 行、第 2 列（从 0 开始编号）的元素。

```cpp
Adata = [1, 2, 3, 4, 5, 6, 7, 8]
A = [[1, 2, 3, 4], [5, 6, 7, 8]]
# To access (1, 2)
# Row major format
rows, cols = 2, 4
A[1][2] == Adata[1 * cols + 2]
# Strides format
strides = (4, 1)
A[1][2] = Adata[1 * strides[0] + 2 * strides[1]]
```

### 测试与编译

1. 实现核函数后，**重新编译 CUDA 代码**。

   **注意**：每次修改 `combine.cu` 后都要重新编译。

   ```bash
   nvcc -o minitorch/cuda_kernels/combine.so --shared src/combine.cu -Xcompiler -fPIC
   ```

2. **测试你的实现**。

   ```bash
   python -m pytest -l -v -k "cuda_one_args"    # for map
   ```

   如果遇到 _Fatal Error_，请检查 CUDA 实现。可以在 CUDA 代码中加上打印语句，查看中间变量的值。

## 第 2 题：实现 Zip 的 CUDA 核函数并集成（25 分）

实现逐元素 Zip 操作的 CUDA 核函数，并将它集成到框架。Zip 将一个二元函数应用到两个输入张量的对应元素上，生成一个形状相同的新张量。例如，对 `[1, 2, 3]` 和 `[4, 5, 6]` 应用加法 `f(x,y) = x + y`，会得到 `[5, 7, 9]`。

### A 部分：实现 zipKernel（20 分）

需要填写的代码位于 `BEGIN HW1_2` 和 `END HW1_2` 之间。

在 `src/combine.cu` 中实现 Zip 的 CUDA 核函数。它会对两个输入张量的对应元素应用一个二元函数。

```cpp
__global__ void zipKernel(scalar_t* out, ...){
    ...
}
```

#### 提示

- 每个线程从两个输入张量中各处理一个元素。
- 两个输入张量的形状应相同，或者可以通过广播对齐。
- 两个输入张量的存储位置都需要根据各自的步幅来计算。
- 检查下标范围，避免越界。

### B 部分：集成 Zip 操作（5 分）

需要填写的代码位于 `BEGIN HW1_2` 和 `END HW1_2` 之间。

在 `minitorch/cuda_kernel_ops.py` 中实现 `zip` 函数。

```python
class CudaKernelOps(TensorOps):
    @staticmethod
    def zip(fn: Callable[[float, float], float]) -> Callable[[Tensor, Tensor], Tensor]:
        ...
```

### 测试与编译

1. **重新编译并测试**。

   ```bash
   nvcc -o minitorch/cuda_kernels/combine.so --shared src/combine.cu -Xcompiler -fPIC
   python -m pytest -l -v -k "cuda_two_args"    # for zip
   ```

## 第 3 题：实现 Reduce 的 CUDA 核函数并集成（25 分）

实现归约（Reduce）操作的 CUDA 核函数，并将它集成到框架。归约用二元函数沿指定维度合并张量元素，得到维度减少的张量。例如，对 `[[1, 2, 3], [4, 5, 6]]` 沿维度 1 求和，会得到 `[6, 15]`。

### A 部分：实现 reduceKernel（20 分）

需要填写的代码位于 `BEGIN HW1_3` 和 `END HW1_3` 之间。

在 `src/combine.cu` 中实现 Reduce 的 CUDA 核函数。归约操作沿指定维度合并元素。

```cpp
__global__ void reduceKernel(scalar_t* out, ...){
    ...
}
```

#### 提示：基本归约

一种简单的并行方案是让每个 Block 负责计算一个输出元素。图 1 展示了求和归约（ReduceSum）的基本思路。在每个 Block 内，想一想怎样根据归约维度 `reduce_dim` 和步幅 `strides`，算出访问下一个待归约元素时要跨过多少个位置。

![图 1：求和归约的基本思路。](hw1/reduce.jpg)

#### 提示：优化归约（可选）

也可以尝试把一次归约内部的计算并行化。Block 内的线程先把数据读入共享内存，再用树形方法并行归约，如图 2 所示。这是一种简单的 ReduceSum 优化方法<sup>1</sup>。在本作业中，还需要考虑怎样用同样的方法实现 ReduceMultiply（求积归约）和 ReduceMax（最大值归约）。

由于多维张量用一段连续的一维数组存储，还需要仔细考虑怎样沿指定轴做归约。可以用辅助函数 `to_index` 和 `index_to_position` 计算所需的下标和存储位置。下面是伪代码。

```cpp
__global__ void reduce0(int *g_idata, int *g_odata) {
    __shared__ int sdata[];
    int pos = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    sdata[tid] = g_idata[i];
    __syncthreads();
    for(int s = 1; s < blockDim.x; s *= 2) {
        if (tid % (2 * s) == 0) {
            sdata[tid] += sdata[tid+s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        g_odata[blockIdx.x] = sdata[0];
    }
}
```

![图 2：归约<sup>1</sup>。](hw1/reduction.png)

### B 部分：集成 Reduce 操作（5 分）

需要填写的代码位于 `BEGIN HW1_3` 和 `END HW1_3` 之间。

在 `minitorch/cuda_kernel_ops.py` 中实现 `reduce` 函数。

```python
class CudaKernelOps(TensorOps):
    @staticmethod
    def reduce(
        fn: Callable[[float, float], float], reduce_value: float = 0.0
    ) -> Callable[[Tensor, int], Tensor]:
        ...
```

### 测试与编译

1. **重新编译并测试**。

   ```bash
   nvcc -o minitorch/cuda_kernels/combine.so --shared src/combine.cu -Xcompiler -fPIC
   python -m pytest -l -v -k "cuda_reduce" # for reduce
   ```

## 第 4 题：实现矩阵乘法的 CUDA 核函数并集成（30 分）

实现矩阵乘法的 CUDA 核函数，并将它集成到框架。矩阵乘法是深度学习最重要的运算之一，也有很大的优化空间。

### A 部分：实现 MatrixMultiplyKernel（25 分）

需要填写的代码位于 `BEGIN HW1_4` 和 `END HW1_4` 之间。

在 `src/combine.cu` 中实现矩阵乘法的 CUDA 核函数。

```cpp
__global__ void MatrixMultiplyKernel(scalar_t* out, ...) {
    ...
}
```

#### 提示：简单并行化

一种简单的并行方案是让每个线程独立计算输出矩阵中的一个元素，如图 3 所示。下面是伪代码。更多细节见 [《Programming Massively Parallel Processors》第 4 版](https://learning.oreilly.com/library/view/programming-massively-parallel/9780323984638/?sso_link=yes&sso_link_from=cmu-edu)第 3.4 节“矩阵乘法”。

```cpp
__global__ void mm(float A[N][N], float B[N][N], float C[N][N]) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int row = idx / N;
    int col = idx % N;
    if (row < N && col < N) {
        float sum = 0.0;
        for (int k = 0; k < N; k++) {
            sum += A[row][k] * B[k][col];
        }
        C[row][col] = sum;
    }
}
```

![图 3：简单并行化。](hw1/simple_parallel.png)

#### 提示：用共享内存分块（可选）

图 4 展示了用共享内存分块（tiling）来加速矩阵乘法的方法。让每个线程各自计算一个输出元素，资源开销较大。可以让每个 Block 负责输出矩阵中一块形状为 `[S, S]` 的区域，再由块内线程并行计算结果。块内每个线程负责 `[Si, L] × [L, Si]` 乘法中的一小部分，并访问块内的共享内存。下面是伪代码。更多细节见 [《Programming Massively Parallel Processors》第 4 版](https://learning.oreilly.com/library/view/programming-massively-parallel/9780323984638/?sso_link=yes&sso_link_from=cmu-edu)第 5.4 节“分块矩阵乘法核函数”。

```cpp
__global__ void mm(float A[N][N], float B[N][N], float C[N][N]) {
    __shared__ float sA[S][L], sB[L][S];
    float tC[S][S] = [0];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    for (int ks = 0; ks < N; ks += L) {
        sA[:, :] = A[i:i+S, ks:ks+L];
        sB[:, :] = B[ks:ks+L, j:j+S]
        __syncthreads();
        for (int ki = 0; ki < L; ++ki) {
            tC[:] += sA[:][ki] * sB[ki][:];
        }
        __syncthreads();
    }
    C[i][j] = tC[:];
}
```

![图 4：用共享内存分块。](hw1/block_level_parallel.png)

### B 部分：集成矩阵乘法（5 分）

需要填写的代码位于 `BEGIN HW1_4` 和 `END HW1_4` 之间。

在 `minitorch/cuda_kernel_ops.py` 中实现 `matrix_multiply` 函数。

```python
class CudaKernelOps(TensorOps):
    @staticmethod
    def matrix_multiply(a: Tensor, b: Tensor) -> Tensor:
        ...
```

### 测试与编译

1. **重新编译并测试**。

   ```bash
   nvcc -o minitorch/cuda_kernels/combine.so --shared src/combine.cu -Xcompiler -fPIC
   python -m pytest -l -v -k "cuda_matmul" # for matrix multiplication
   ```

## 第 5 题：最终集成测试（5 分）

正确实现所有函数后，应能通过全部 CUDA 测试。

```bash
python -m pytest -l -v -k "cuda"
```

**注意**：集成测试比各题单独运行的测试覆盖更多情况。如果前面各题的测试都通过了，但集成测试失败，请回头检查实现。

## 提交作业

请把整个 `llmsys_hw1` 目录打包成 ZIP 文件并提交到 Canvas。评分系统会自动编译你的代码，并用未公开的测试用例评分。

## 常见问题

1. **我觉得 CUDA 代码是对的，可测试没通过，该怎么办？** 每次修改 CUDA 核函数后都要重新编译。如果用的是 Google Colab，也可以重启运行时里的内核，然后再试一次。
2. **CUDA 核函数出现内存访问错误，要检查什么？** 常见原因有线程下标越界、步幅计算错误，以及访问共享内存时出现竞态条件。检查下标范围，并在需要块内同步时使用 `__syncthreads()`。
3. **矩阵乘法核函数太慢，怎么优化？** 可以尝试用共享内存分块。每个线程各自计算一个输出元素的简单实现，可能因为访存效率低而变慢。分块能复用共享内存里的数据，显著提高性能。
4. **怎么调试 CUDA 核函数？** 从简单的测试用例开始，加上越界检查，也可以在核函数中用 `printf` 打印中间结果。打印可能影响性能。同时，检查主机端代码是否正确处理 CUDA 错误。
5. **怎么理解基于步幅的索引？** 步幅让多维数组可以采用不同的内存布局。某个维度的索引加 1 时，该维度的步幅告诉你要在底层存储中跳过多少个元素。先用简单的二维例子练习，再推广到更高维。
6. **写完核函数，要马上接到 Python 接口吗？** 要。这样就能通过 Python 接口立即测试刚写完的核函数。

---

<sup>1</sup>https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf
