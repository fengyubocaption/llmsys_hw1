#include <cuda_runtime.h>
#include <assert.h>
#include <iostream>
#include <sstream>
#include <fstream>

#define BLOCK_DIM 1024
#define MAX_DIMS 10
#define TILE 32

#define ADD_FUNC 1
#define MUL_FUNC 2
#define ID_FUNC 3
#define NEG_FUNC 4
#define LT_FUNC 5
#define EQ_FUNC 6
#define SIGMOID_FUNC 7
#define RELU_FUNC 8
#define RELU_BACK_FUNC 9
#define LOG_FUNC 10
#define LOG_BACK_FUNC 11
#define EXP_FUNC 12
#define INV_FUNC 13
#define INV_BACK_FUNC 14
#define IS_CLOSE_FUNC 15
#define MAX_FUNC 16
#define POW 17
#define TANH 18

__device__ float fn(int fn_id, float x, float y = 0)
{
  switch (fn_id)
  {
  case ADD_FUNC:
  {
    return x + y;
  }
  case MUL_FUNC:
  {
    return x * y;
  }
  case ID_FUNC:
  {
    return x;
  }
  case NEG_FUNC:
  {
    return -x;
  }
  case LT_FUNC:
  {
    if (x < y)
    {
      return 1.0;
    }
    else
    {
      return 0.0;
    }
  }
  case EQ_FUNC:
  {
    if (x == y)
    {
      return 1.0;
    }
    else
    {
      return 0.0;
    }
  }
  case SIGMOID_FUNC:
  {
    if (x >= 0)
    {
      return 1.0 / (1.0 + exp(-x));
    }
    else
    {
      return exp(x) / (1.0 + exp(x));
    }
  }
  case RELU_FUNC:
  {
    return max(x, 0.0);
  }
  case RELU_BACK_FUNC:
  {
    if (x > 0)
    {
      return y;
    }
    else
    {
      return 0.0;
    }
  }
  case LOG_FUNC:
  {
    return log(x + 1e-6);
  }
  case LOG_BACK_FUNC:
  {
    return y / (x + 1e-6);
  }
  case EXP_FUNC:
  {
    return exp(x);
  }
  case INV_FUNC:
  {
    return float(1.0 / x);
  }
  case INV_BACK_FUNC:
  {
    return -(1.0 / (x * x)) * y;
  }
  case IS_CLOSE_FUNC:
  {
    return (x - y < 1e-2) && (y - x < 1e-2);
  }
  case MAX_FUNC:
  {
    if (x > y)
    {
      return x;
    }
    else
    {
      return y;
    }
  }
  case POW:
  {
    return pow(x, y);
  }
  case TANH:
  {
    return tanh(x);
  }
  default:
  {
    return x + y;
  }
  }
}

__device__ int index_to_position(const int *index, const int *strides, int num_dims)
{
  /**
   * 根据步幅（stride），把张量的多维下标换算成一维存储偏移。
   * 偏移以元素个数为单位。
   * 参数
   *    index 为由整数组成的多维下标。
   *    strides 为张量各维度的步幅。
   *    num_dims 为张量的维数。例如，形状为 [2, 3, 4] 的张量有 3 个维度。
   *
   * 返回值
   *    一维存储中的偏移，类型为 int。
   */
  int position = 0;
  for (int i = 0; i < num_dims; ++i)
  {
    position += index[i] * strides[i];
  }
  return position;
}

__device__ void to_index(int ordinal, const int *shape, int *out_index, int num_dims)
{
  /**
   * 根据形状把逻辑序号换算成多维下标。依次枚举 0 到元素总数减 1，
   * 会恰好得到每个下标一次。实际存储布局可能使它与 index_to_position 互不为逆。
   * 参数
   *    ordinal 为要转换的逻辑序号。
   *    shape 为张量的形状。
   *    out_index 用于接收转换后的多维下标。
   *    num_dims 为张量的维数。
   *
   * 返回值
   *    无。结果写入 out_index。
   */
  int cur_ord = ordinal;
  for (int i = num_dims - 1; i >= 0; --i)
  {
    int sh = shape[i];
    out_index[i] = cur_ord % sh;
    cur_ord /= sh;
  }
}

__device__ void broadcast_index(const int *big_index, const int *big_shape, const int *shape, int *out_index, int num_dims_big, int num_dims)
{
  /**
   * 按照广播规则，把大张量中的下标 big_index 映射到小张量中的下标 out_index。
   * 两个形状按末尾维度对齐，忽略大张量多出的前导维度。
   * 小张量中长度为 1 的维度始终取下标 0。
   *
   * 参数
   *    big_index 为大张量的多维下标。
   *    big_shape 为大张量的形状。
   *    shape 为小张量的形状。
   *    out_index 用于接收小张量的多维下标。
   *    num_dims_big 为大张量的维数。
   *    num_dims 为小张量的维数。
   *
   * 返回值
   *    无。结果写入 out_index。
   */
  for (int i = 0; i < num_dims; ++i)
  {
    if (shape[i] > 1)
    {
      out_index[i] = big_index[i + (num_dims_big - num_dims)];
    }
    else
    {
      out_index[i] = 0;
    }
  }
}

__global__ void mapKernel(
    float *out,
    int *out_shape,
    int *out_strides,
    int out_size,
    float *in_storage,
    int *in_shape,
    int *in_strides,
    int shape_size,
    int fn_id)
{
  /**
   * Map 操作将同一个一元函数应用到输入的每个元素，并把结果写入输出。
   * 并行化方式是让每个线程负责一个输出元素。
   *
   * 可以用到以下辅助函数。
   * - index_to_position 根据步幅把多维下标换算成一维存储偏移。
   * - to_index 根据张量形状把逻辑序号换算成多维下标。
   * - broadcast_index 按照广播规则把输出下标映射到输入下标。
   *
   * 参数
   *  out 为存放结果的一维连续缓冲区，长度为 out_size。
   *  out_shape 为输出张量的形状。
   *  out_strides 为输出张量各维度的步幅。
   *  out_size 为输出张量的元素总数。
   *  in_storage 为存放输入的一维连续缓冲区，长度为 in_size。
   *  in_shape 为输入张量的形状。
   *  in_strides 为输入张量各维度的步幅。
   *  shape_size 为输入和输出张量的维数，这里假设两者维数相同。
   *  fn_id 为要应用到输入元素的一元函数编号。
   *
   * 返回值
   *  无。结果写入 out。
   */

  int out_index[MAX_DIMS];
  int in_index[MAX_DIMS];

  /// BEGIN HW1_1
  // 提示
  // 1. 算出当前线程负责的输出元素序号。
  const int ordinal = blockIdx.x * blockDim.x + threadIdx.x;
  if (ordinal >= out_size)
  {
    return;
  }

  // 2. 根据 out_shape 把该序号换算成多维下标 out_index。
  to_index(ordinal, out_shape, out_index, shape_size);

  // 3. 根据 in_shape 和广播规则，将 out_index 映射为 in_index（某些情况下可省略）。
  broadcast_index(out_index, out_shape, in_shape, in_index, shape_size, shape_size);

  // 4. 用 in_index 和 in_strides 计算输入元素的存储偏移。
  const int in_position = index_to_position(in_index, in_strides, shape_size);

  // 5. 用 out_index 和 out_strides 计算输出元素的存储偏移。
  const int out_position = index_to_position(out_index, out_strides, shape_size);

  // 6. 对输入元素应用一元函数，把结果写入 out。
  out[out_position] = fn(fn_id, in_storage[in_position]);
  
  /// END HW1_1
}

__global__ void zipKernel(
    float *out,
    int *out_shape,
    int *out_strides,
    int out_size,
    int out_shape_size,
    float *a_storage,
    int *a_shape,
    int *a_strides,
    int a_shape_size,
    float *b_storage,
    int *b_shape,
    int *b_strides,
    int b_shape_size,
    int fn_id)
{
  /**
   * Zip 操作将一个二元函数应用到输入 a 和 b 的对应元素上，并把结果写入输出。
   * 并行化方式是让每个线程负责一个输出元素。
   *
   * 可以用到以下辅助函数。
   * - index_to_position 根据步幅把多维下标换算成一维存储偏移。
   * - to_index 根据张量形状把逻辑序号换算成多维下标。
   * - broadcast_index 按照广播规则把输出下标映射到各个输入的下标。
   *
   * 参数
   *  out 为存放结果的一维连续缓冲区，长度为 out_size。
   *  out_shape 为输出张量的形状。
   *  out_strides 为输出张量各维度的步幅。
   *  out_size 为输出张量的元素总数。
   *  out_shape_size 为输出张量的维数。
   *  a_storage 为存放输入 a 的一维连续缓冲区。
   *  a_shape 为输入 a 的形状。
   *  a_strides 为输入 a 各维度的步幅。
   *  a_shape_size 为输入 a 的维数。
   *  b_storage 为存放输入 b 的一维连续缓冲区。
   *  b_shape 为输入 b 的形状。
   *  b_strides 为输入 b 各维度的步幅。
   *  b_shape_size 为输入 b 的维数。
   *  fn_id 为要应用到 a 和 b 对应元素上的二元函数编号。
   *
   *
   * 返回值
   *  无。结果写入 out。
   */

  int out_index[MAX_DIMS];
  int a_index[MAX_DIMS];
  int b_index[MAX_DIMS];

  /// BEGIN HW1_2
  /// TODO
  // 提示
  // 1. 算出当前线程负责的输出元素序号。
  const int ordinal = blockIdx.x * blockDim.x + threadIdx.x;
  if (ordinal >= out_size)
  {
    return;
  }

  // 2. 根据 out_shape 把该序号换算成多维下标 out_index。
  to_index(ordinal, out_shape, out_index, shape_size);

  // 3. 用 out_index 和 out_strides 计算输出元素的存储偏移。
  const int out_position = index_to_position(out_index, out_strides, shape_size);

  // 4. 根据 a_shape 和广播规则，将 out_index 映射为 a_index。
  broadcast_index(out_index, out_shape, a_shape, a_index, shape_size, a_shape_size);

  // 5. 用 a_index 和 a_strides 计算输入 a 中元素的存储偏移。
  const int a_position = index_to_position(a_index, a_strides, a_shape_size);

  // 6. 根据 b_shape 和广播规则，将 out_index 映射为 b_index。
  broadcast_index(out_index, out_shape, b_shape, b_index, shape_size, b_shape_size);

  // 7. 用 b_index 和 b_strides 计算输入 b 中元素的存储偏移。
  const int b_position = index_to_position(b_index, b_strides, b_shape_size);

  // 8. 对 a 和 b 的对应元素应用二元函数，把结果写入 out。
  out[out_position] = fn(fn_id, a_storage[a_position], b_storage[b_position]);
  
  if (ordinal >= out_size)
  {
    return;
  }
  /// END HW1_2
}

__global__ void reduceKernel(
    float *out,
    int *out_shape,
    int *out_strides,
    int out_size,
    float *a_storage,
    int *a_shape,
    int *a_strides,
    int reduce_dim,
    float reduce_value,
    int shape_size,
    int fn_id)
{
  /**
   * Reduce 操作沿指定维度合并输入 a 中的元素，并把结果写入输出。
   * 并行化方式
   * 各个输出元素对应的归约可以并行计算。
   * 例如，a = [[1, 2, 3], [4, 5, 6]]，可以分别计算 reduce([1, 2, 3]) 和 reduce([4, 5, 6])。
   *
   * 可以用到以下辅助函数。
   * - index_to_position 根据步幅把多维下标换算成一维存储偏移。
   * - to_index 根据张量形状把逻辑序号换算成多维下标。
   *
   * 参数
   *  out 为存放结果的一维连续缓冲区，长度为 out_size。
   *  out_shape 为输出张量的形状。
   *  out_strides 为输出张量各维度的步幅。
   *  out_size 为输出张量的元素总数。
   *  a_storage 为存放输入 a 的一维连续缓冲区。
   *  a_shape 为输入 a 的形状。
   *  a_strides 为输入 a 各维度的步幅。
   *  reduce_dim 为执行归约的维度。
   *  reduce_value 为归约的初始值。
   *  shape_size 为输入和输出张量的维数，要求两者维数相同。
   *  fn_id 为归约函数编号，目前只支持求和、求积和求最大值。
   *
   *
   * 返回值
   *  无。结果写入 out。
   */

  __shared__ double cache[BLOCK_DIM]; // 如需用共享内存存放中间结果，可以取消本行注释。
  int out_index[MAX_DIMS];

  /// BEGIN HW1_3
  const int ordinal = blockIdx.x;
  const int tid = threadIdx.x;
  const int threads = blockDim.x;

  to_index(ordinal, out_shape, out_index, shape_size);
  const int input_start = index_to_position(out_index, a_strides, shape_size);
  //步幅
  const int step = a_strides[reduce_dim];
  //需要归约的长度
  const int length = a_shape[reduce_dim];
  //active 代表当前 block 中参与归约的线程数，取 length 和 threads 的最小值
  const int active = length < threads ? length : threads;

  //归约长度超过线程数时，线程需要循环处理多个元素
  if (tid < active)
  {
    float partial = a_storage[input_start + tid * step];
    for (int i = tid + threads; i < length; i += threads)
    {
      partial = fn(fn_id, partial, a_storage[input_start + i * step]);
    }
    cache[tid] = partial;
  }
  __syncthreads();
  
  for (int s = 1; s < active; s *= 2)
  {
    if (tid % (2 * s) == 0 && tid + s < active)
    {
      cache[tid] = fn(fn_id, cache[tid], cache[tid + s]);
    }
    __syncthreads();
  }

  if (tid == 0)
  {
    float result = reduce_value;
    if (active > 0)
    {
      result = fn(fn_id, result, cache[0]);
    }
    const int output_position = index_to_position(out_index, out_strides, shape_size);
    out[output_position] = result;
  }
  /// END HW1_3
}

__global__ void MatrixMultiplyKernel(
    float *out,
    const int *out_shape,
    const int *out_strides,
    float *a_storage,
    const int *a_shape,
    const int *a_strides,
    float *b_storage,
    const int *b_shape,
    const int *b_strides)
{
  /**
   * 将两个紧凑存储的矩阵相乘，结果也按紧凑布局存储。输入 a 和 b 按批次组织，
   * 形状分别为 [batch_size, m, n] 和 [batch_size, n, p]。
   * 要求
   * - 先把数据搬入共享内存。
   * - a 和 b 的每个元素只读取一次。
   * - 每个核函数只向全局内存写入一次。
   * 保证 a_shape[0] == b_shape[0]、a_shape[2] == b_shape[1]，
   * 且 out_shape[0] == a_shape[0]、out_shape[1] == a_shape[1]、out_shape[2] == b_shape[2]。
   *
   * 参数
   *   out 为存放结果的一维连续缓冲区，长度为 batch_size × m × p。
   *   out_shape 为输出张量的形状。
   *   out_strides 为输出张量各维度的步幅。
   *   a_storage 为存放输入 a 的一维连续缓冲区，长度为 batch_size × m × n。
   *   a_shape 为输入 a 的形状。
   *   a_strides 为输入 a 各维度的步幅。
   *   b_storage 为存放输入 b 的一维连续缓冲区，长度为 batch_size × n × p。
   *   b_shape 为输入 b 的形状。
   *   b_strides 为输入 b 各维度的步幅。
   *
   * 返回值
   *   无。结果写入 out。
   */

  __shared__ float a_shared[TILE][TILE];
  __shared__ float b_shared[TILE][TILE];

  // 每个 Block 负责某个批次中的一部分输出矩阵。
  // 块内所有线程协作计算这部分输出。
  int batch = blockIdx.z;
  int a_batch_stride = a_shape[0] > 1 ? a_strides[0] : 0;
  int b_batch_stride = b_shape[0] > 1 ? b_strides[0] : 0;

  /// BEGIN HW1_4
  // Grid 的 x、y 分别定位行块和列块，块内让相邻的 x 线程读取相邻列。
  const int local_row = threadIdx.y;
  const int local_col = threadIdx.x;
  const int row = blockIdx.x * TILE + local_row;
  const int col = blockIdx.y * TILE + local_col;
  const int n = a_shape[2];
  // 固定 A 的行和 B 的列，每轮只沿公共维度移动。
  const int a_start = batch * a_batch_stride + row * a_strides[1];
  const int b_start = batch * b_batch_stride + col * b_strides[2];
  float sum = 0.0f;

  for (int start = 0; start < n; start += TILE)
  {
    // 边缘分块越界的位置补零，所有线程都参与加载和同步。
    const int a_col = start + local_col;
    const int b_row = start + local_row;
    a_shared[local_row][local_col] = (row < out_shape[1] && a_col < n)
        ? a_storage[a_start + a_col * a_strides[2]]
        : 0.0f;
    b_shared[local_row][local_col] = (b_row < n && col < out_shape[2])
        ? b_storage[b_start + b_row * b_strides[1]]
        : 0.0f;
    __syncthreads();

    for (int k = 0; k < TILE; ++k)
    {
      sum += a_shared[local_row][k] * b_shared[k][local_col];
    }
    // 等所有线程读完本轮数据，再覆盖共享内存。
    __syncthreads();
  }

  if (row < out_shape[1] && col < out_shape[2])
  {
    const int out_index[] = {batch, row, col};
    out[index_to_position(out_index, out_strides, 3)] = sum;
  }
  /// END HW1_4
}

extern "C"
{

  void MatrixMultiply(
      float *out,
      int *out_shape,
      int *out_strides,
      float *a_storage,
      int *a_shape,
      int *a_strides,
      float *b_storage,
      int *b_shape,
      int *b_strides,
      int batch, int m, int p)
  {
    int n = a_shape[2];

    // 在 GPU 上分配显存。
    float *d_out, *d_a, *d_b;
    cudaMalloc(&d_a, batch * m * n * sizeof(float));
    cudaMalloc(&d_b, batch * n * p * sizeof(float));
    cudaMalloc(&d_out, batch * m * p * sizeof(float));

    int *d_out_shape, *d_out_strides, *d_a_shape, *d_a_strides, *d_b_shape, *d_b_strides;
    cudaMalloc(&d_out_shape, 3 * sizeof(int));
    cudaMalloc(&d_out_strides, 3 * sizeof(int));
    cudaMalloc(&d_a_shape, 3 * sizeof(int));
    cudaMalloc(&d_a_strides, 3 * sizeof(int));
    cudaMalloc(&d_b_shape, 3 * sizeof(int));
    cudaMalloc(&d_b_strides, 3 * sizeof(int));

    // 把数据从 CPU 内存复制到 GPU 显存。
    cudaMemcpy(d_a, a_storage, batch * m * n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b_storage, batch * n * p * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_out_shape, out_shape, 3 * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_out_strides, out_strides, 3 * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_a_shape, a_shape, 3 * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_a_strides, a_strides, 3 * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b_shape, b_shape, 3 * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b_strides, b_strides, 3 * sizeof(int), cudaMemcpyHostToDevice);

    int threadsPerBlock = 32;
    dim3 blockDims(threadsPerBlock, threadsPerBlock, 1); // 根据实际需求调整这些值。
    dim3 gridDims((m + threadsPerBlock - 1) / threadsPerBlock, (p + threadsPerBlock - 1) / threadsPerBlock, batch);
    MatrixMultiplyKernel<<<gridDims, blockDims>>>(
        d_out, d_out_shape, d_out_strides, d_a, d_a_shape, d_a_strides, d_b, d_b_shape, d_b_strides);

    // 把计算结果复制回 CPU 内存。
    cudaMemcpy(out, d_out, batch * m * p * sizeof(float), cudaMemcpyDeviceToHost);

    cudaDeviceSynchronize();

    // 检查 CUDA 执行是否出错。
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
      fprintf(stderr, "Matmul Error: %s\n", cudaGetErrorString(err));
      exit(EXIT_FAILURE);
    }

    // 释放 GPU 显存。
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_out);
    cudaFree(d_out_shape);
    cudaFree(d_out_strides);
    cudaFree(d_a_shape);
    cudaFree(d_a_strides);
    cudaFree(d_b_shape);
    cudaFree(d_b_strides);
  }

  void tensorMap(
      float *out,
      int *out_shape,
      int *out_strides,
      int out_size,
      float *in_storage,
      int *in_shape,
      int *in_strides,
      int in_size,
      int shape_size,
      int fn_id)
  {
    float *d_out, *d_in;
    // 在 GPU 上分配显存。
    cudaMalloc(&d_out, out_size * sizeof(float));
    cudaMalloc(&d_in, in_size * sizeof(float));

    int *d_out_shape, *d_out_strides, *d_in_shape, *d_in_strides;
    cudaMalloc(&d_out_shape, shape_size * sizeof(int));
    cudaMalloc(&d_out_strides, shape_size * sizeof(int));
    cudaMalloc(&d_in_shape, shape_size * sizeof(int));
    cudaMalloc(&d_in_strides, shape_size * sizeof(int));

    // 把数据从主机端（CPU）复制到设备端（GPU）。
    cudaMemcpy(d_in, in_storage, in_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_out_shape, out_shape, shape_size * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_out_strides, out_strides, shape_size * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_in_shape, in_shape, shape_size * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_in_strides, in_strides, shape_size * sizeof(int), cudaMemcpyHostToDevice);

    int threadsPerBlock = 32;
    int blocksPerGrid = (out_size + threadsPerBlock - 1) / threadsPerBlock;
    mapKernel<<<blocksPerGrid, threadsPerBlock>>>(
        d_out, d_out_shape, d_out_strides, out_size,
        d_in, d_in_shape, d_in_strides,
        shape_size, fn_id);

    // 把计算结果复制回 CPU 内存。
    cudaMemcpy(out, d_out, out_size * sizeof(float), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();

    // 检查 CUDA 执行是否出错。
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
      fprintf(stderr, "Map Error: %s\n", cudaGetErrorString(err));
      exit(EXIT_FAILURE);
    }

    // 释放 GPU 显存。
    cudaFree(d_in);
    cudaFree(d_out);
    cudaFree(d_out_shape);
    cudaFree(d_out_strides);
    cudaFree(d_in_shape);
    cudaFree(d_in_strides);
  }

  void tensorZip(
      float *out,
      int *out_shape,
      int *out_strides,
      int out_size,
      int out_shape_size,
      float *a_storage,
      int *a_shape,
      int *a_strides,
      int a_size,
      int a_shape_size,
      float *b_storage,
      int *b_shape,
      int *b_strides,
      int b_size,
      int b_shape_size,
      int fn_id)
  {
    // 在 GPU 上分配显存。
    float *d_out, *d_a, *d_b;
    cudaMalloc(&d_a, a_size * sizeof(float));
    cudaMalloc(&d_b, b_size * sizeof(float));
    cudaMalloc(&d_out, out_size * sizeof(float));

    int *d_out_shape, *d_out_strides, *d_a_shape, *d_a_strides, *d_b_shape, *d_b_strides;
    cudaMalloc(&d_out_shape, out_shape_size * sizeof(int));
    cudaMalloc(&d_out_strides, out_shape_size * sizeof(int));
    cudaMalloc(&d_a_shape, a_shape_size * sizeof(int));
    cudaMalloc(&d_a_strides, a_shape_size * sizeof(int));
    cudaMalloc(&d_b_shape, b_shape_size * sizeof(int));
    cudaMalloc(&d_b_strides, b_shape_size * sizeof(int));

    // 把数据从 CPU 内存复制到 GPU 显存。
    cudaMemcpy(d_a, a_storage, a_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b_storage, b_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_out_shape, out_shape, out_shape_size * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_out_strides, out_strides, out_shape_size * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_a_shape, a_shape, a_shape_size * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_a_strides, a_strides, a_shape_size * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b_shape, b_shape, b_shape_size * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b_strides, b_strides, b_shape_size * sizeof(int), cudaMemcpyHostToDevice);

    // 启动 CUDA 核函数。
    int threadsPerBlock = 32;
    int blocksPerGrid = (out_size + threadsPerBlock - 1) / threadsPerBlock;
    zipKernel<<<blocksPerGrid, threadsPerBlock>>>(
        d_out, d_out_shape, d_out_strides, out_size, out_shape_size,
        d_a, d_a_shape, d_a_strides, a_shape_size,
        d_b, d_b_shape, d_b_strides, b_shape_size,
        fn_id);

    // 把计算结果复制回 CPU 内存。
    cudaMemcpy(out, d_out, out_size * sizeof(float), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();

    // 检查 CUDA 执行是否出错。
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
      fprintf(stderr, "Zip Error: %s\n", cudaGetErrorString(err));
      exit(EXIT_FAILURE);
    }

    // 释放 GPU 显存。
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_out);
    cudaFree(d_out_shape);
    cudaFree(d_out_strides);
    cudaFree(d_a_shape);
    cudaFree(d_a_strides);
    cudaFree(d_b_shape);
    cudaFree(d_b_strides);
  }

  void tensorReduce(
      float *out,
      int *out_shape,
      int *out_strides,
      int out_size,
      float *a_storage,
      int *a_shape,
      int *a_strides,
      int reduce_dim,
      float reduce_value,
      int shape_size,
      int fn_id)
  {
    // 在 GPU 上分配显存。
    int a_size = out_size * a_shape[reduce_dim];
    float *d_out, *d_a;
    cudaMalloc(&d_out, out_size * sizeof(float));
    cudaMalloc(&d_a, a_size * sizeof(float));

    int *d_out_shape, *d_out_strides, *d_a_shape, *d_a_strides;
    cudaMalloc(&d_out_shape, shape_size * sizeof(int));
    cudaMalloc(&d_out_strides, shape_size * sizeof(int));
    cudaMalloc(&d_a_shape, shape_size * sizeof(int));
    cudaMalloc(&d_a_strides, shape_size * sizeof(int));

    // 把数据从 CPU 内存复制到 GPU 显存。
    cudaMemcpy(d_a, a_storage, a_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_out_shape, out_shape, shape_size * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_out_strides, out_strides, shape_size * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_a_shape, a_shape, shape_size * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_a_strides, a_strides, shape_size * sizeof(int), cudaMemcpyHostToDevice);

    // 启动 CUDA 核函数。
    int threadsPerBlock = 32;
    // int blocksPerGrid = (out_size + threadsPerBlock - 1) / threadsPerBlock;
    // 树形归约的方式，block 数量设置为输出元素数量
    int blocksPerGrid = out_size;
    reduceKernel<<<blocksPerGrid, threadsPerBlock>>>(
        d_out, d_out_shape, d_out_strides, out_size,
        d_a, d_a_shape, d_a_strides,
        reduce_dim, reduce_value, shape_size, fn_id);

    // 把计算结果复制回 CPU 内存。
    cudaMemcpy(out, d_out, out_size * sizeof(float), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();

    // 检查 CUDA 执行是否出错。
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
      fprintf(stderr, "Reduce Error: %s\n", cudaGetErrorString(err));
      exit(EXIT_FAILURE);
    }

    // 释放 GPU 显存。
    cudaFree(d_a);
    cudaFree(d_out);
    cudaFree(d_out_shape);
    cudaFree(d_out_strides);
    cudaFree(d_a_shape);
    cudaFree(d_a_strides);
  }
}
