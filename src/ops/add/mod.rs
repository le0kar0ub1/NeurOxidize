use crate::ops::operator::Operator;
use crate::tensor::Tensor;
use crate::onnx::onnx_proto::NodeProto;

pub struct Add;

impl Add {
    /// Compute broadcast output shape (NumPy-style)
    fn broadcast_shape(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
        let max_rank = a.len().max(b.len());
        let mut result = vec![0; max_rank];

        for i in 0..max_rank {
            let dim_a = if i < max_rank - a.len() { 1 } else { a[i - (max_rank - a.len())] };
            let dim_b = if i < max_rank - b.len() { 1 } else { b[i - (max_rank - b.len())] };

            if dim_a == dim_b {
                result[i] = dim_a;
            } else if dim_a == 1 {
                result[i] = dim_b;
            } else if dim_b == 1 {
                result[i] = dim_a;
            } else {
                return None; // Incompatible shapes
            }
        }
        Some(result)
    }

    /// Convert flat index to multi-dimensional indices
    fn flat_to_indices(flat: usize, shape: &[usize]) -> Vec<usize> {
        let mut indices = vec![0; shape.len()];
        let mut remaining = flat;
        for i in (0..shape.len()).rev() {
            indices[i] = remaining % shape[i];
            remaining /= shape[i];
        }
        indices
    }

    /// Convert multi-dimensional indices to flat index, with broadcasting
    fn indices_to_flat_broadcast(indices: &[usize], shape: &[usize], out_rank: usize) -> usize {
        let offset = out_rank - shape.len();
        let mut flat = 0;
        let mut stride = 1;
        for i in (0..shape.len()).rev() {
            // If dimension is 1, broadcast (use index 0)
            let idx = if shape[i] == 1 { 0 } else { indices[offset + i] };
            flat += idx * stride;
            stride *= shape[i];
        }
        flat
    }
}

impl Operator for Add {
    fn run(&self, inputs: &[&Tensor], _node: &NodeProto) -> anyhow::Result<Tensor> {
        let a = inputs[0];
        let b = inputs[1];

        let a_shape = a.shape();
        let b_shape = b.shape();

        // Fast path: same shape
        if a_shape == b_shape {
            let new_data: Vec<f32> = a.data()
                .iter()
                .zip(b.data().iter())
                .map(|(&x, &y)| x + y)
                .collect();
            return Ok(Tensor::new(new_data, a_shape.to_vec()));
        }

        // Compute broadcast shape
        let out_shape = Self::broadcast_shape(a_shape, b_shape)
            .ok_or_else(|| anyhow::anyhow!(
                "Add: shapes {:?} and {:?} are not broadcastable",
                a_shape, b_shape
            ))?;

        let out_size: usize = out_shape.iter().product();
        let mut output = vec![0.0f32; out_size];

        let a_data = a.data();
        let b_data = b.data();

        for i in 0..out_size {
            let indices = Self::flat_to_indices(i, &out_shape);
            let a_idx = Self::indices_to_flat_broadcast(&indices, a_shape, out_shape.len());
            let b_idx = Self::indices_to_flat_broadcast(&indices, b_shape, out_shape.len());
            output[i] = a_data[a_idx] + b_data[b_idx];
        }

        Ok(Tensor::new(output, out_shape))
    }
}
