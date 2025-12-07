//! MatMul operator implementation (Matrix multiplication)

use crate::ops::operator::Operator;
use crate::tensor::Tensor;
use crate::onnx::onnx_proto::NodeProto;

pub struct MatMul;

impl MatMul {
    /// Perform 2D matrix multiplication: (M, K) @ (K, N) -> (M, N)
    fn matmul_2d(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut result = vec![0.0f32; m * n];
        
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for p in 0..k {
                    sum += a[i * k + p] * b[p * n + j];
                }
                result[i * n + j] = sum;
            }
        }
        
        result
    }

    /// Extract batch dimensions and matrix dimensions from shape
    /// Returns (batch_dims, m, k) for input shapes
    fn parse_shape(shape: &[usize]) -> (Vec<usize>, usize, usize) {
        match shape.len() {
            0 => (vec![], 1, 1),
            1 => (vec![], shape[0], 1), // Treat 1D as column vector
            2 => (vec![], shape[0], shape[1]),
            _ => {
                let batch = shape[..shape.len() - 2].to_vec();
                let m = shape[shape.len() - 2];
                let k = shape[shape.len() - 1];
                (batch, m, k)
            }
        }
    }

    /// Compute broadcasted batch shape
    fn broadcast_batch_shape(a_batch: &[usize], b_batch: &[usize]) -> Option<Vec<usize>> {
        let max_rank = a_batch.len().max(b_batch.len());
        let mut result = vec![1; max_rank];

        for i in 0..max_rank {
            let dim_a = if i < max_rank - a_batch.len() {
                1
            } else {
                a_batch[i - (max_rank - a_batch.len())]
            };
            let dim_b = if i < max_rank - b_batch.len() {
                1
            } else {
                b_batch[i - (max_rank - b_batch.len())]
            };

            if dim_a == dim_b {
                result[i] = dim_a;
            } else if dim_a == 1 {
                result[i] = dim_b;
            } else if dim_b == 1 {
                result[i] = dim_a;
            } else {
                return None; // Incompatible
            }
        }
        Some(result)
    }

    /// Compute flat index with broadcasting
    fn broadcast_index(logical_idx: &[usize], shape: &[usize], out_rank: usize) -> usize {
        let offset = out_rank - shape.len();
        let mut flat = 0;
        let mut stride = 1;
        
        for i in (0..shape.len()).rev() {
            let idx = if shape[i] == 1 {
                0 // Broadcast dimension
            } else {
                logical_idx[offset + i]
            };
            flat += idx * stride;
            stride *= shape[i];
        }
        flat
    }
}

impl Operator for MatMul {
    fn run(&self, inputs: &[&Tensor], _node: &NodeProto) -> anyhow::Result<Tensor> {
        if inputs.len() != 2 {
            return Err(anyhow::anyhow!("MatMul: expected 2 inputs, got {}", inputs.len()));
        }

        let a = inputs[0];
        let b = inputs[1];

        let a_shape = a.shape();
        let b_shape = b.shape();

        // Parse shapes
        let (a_batch, a_m, a_k) = Self::parse_shape(a_shape);
        let (b_batch, b_k, b_n) = Self::parse_shape(b_shape);

        // Check that inner dimensions match
        if a_k != b_k {
            return Err(anyhow::anyhow!(
                "MatMul: inner dimensions mismatch: {} vs {}",
                a_k, b_k
            ));
        }

        // Compute output batch shape
        let out_batch = Self::broadcast_batch_shape(&a_batch, &b_batch)
            .ok_or_else(|| anyhow::anyhow!(
                "MatMul: batch dimensions {:?} and {:?} are not broadcastable",
                a_batch, b_batch
            ))?;

        // Build output shape
        let mut out_shape = out_batch.clone();
        out_shape.push(a_m);
        out_shape.push(b_n);

        // Fast path: simple 2D matrix multiplication
        if a_batch.is_empty() && b_batch.is_empty() {
            let result = Self::matmul_2d(a.data(), b.data(), a_m, a_k, b_n);
            return Ok(Tensor::new(result, out_shape));
        }

        // Batched matrix multiplication
        let batch_size: usize = out_batch.iter().product();
        let mut output = vec![0.0f32; batch_size * a_m * b_n];

        let a_data = a.data();
        let b_data = b.data();

        // Iterate over all batch indices
        for batch_idx in 0..batch_size {
            // Convert flat batch index to multi-dimensional indices
            let mut batch_indices = vec![0; out_batch.len()];
            let mut remaining = batch_idx;
            for i in (0..out_batch.len()).rev() {
                batch_indices[i] = remaining % out_batch[i];
                remaining /= out_batch[i];
            }

            // Get the corresponding batch indices in a and b (with broadcasting)
            let a_batch_idx = if a_batch.is_empty() {
                0
            } else {
                Self::broadcast_index(&batch_indices, &a_batch, out_batch.len())
            };
            let b_batch_idx = if b_batch.is_empty() {
                0
            } else {
                Self::broadcast_index(&batch_indices, &b_batch, out_batch.len())
            };

            // Offset into the data arrays for this batch
            let a_offset = a_batch_idx * a_m * a_k;
            let b_offset = b_batch_idx * b_k * b_n;
            let out_offset = batch_idx * a_m * b_n;

            // Perform matrix multiplication for this batch
            let a_slice = &a_data[a_offset..a_offset + a_m * a_k];
            let b_slice = &b_data[b_offset..b_offset + b_k * b_n];
            let result = Self::matmul_2d(a_slice, b_slice, a_m, a_k, b_n);

            output[out_offset..out_offset + a_m * b_n].copy_from_slice(&result);
        }

        Ok(Tensor::new(output, out_shape))
    }
}

