//! Reshape operator implementation

use crate::ops::operator::Operator;
use crate::tensor::Tensor;
use crate::onnx::onnx_proto::NodeProto;

pub struct Reshape;

impl Reshape {
    /// Compute the output shape from the input shape and target shape specification
    /// Handles special values:
    /// - 0: copy the corresponding dimension from input
    /// - -1: infer this dimension from the total size
    fn compute_shape(input_shape: &[usize], target_shape: &[i64]) -> anyhow::Result<Vec<usize>> {
        let input_size: usize = input_shape.iter().product();
        let mut output_shape = Vec::with_capacity(target_shape.len());
        let mut infer_idx = None;

        // First pass: handle 0 and -1, compute known dimensions
        for (i, &dim) in target_shape.iter().enumerate() {
            if dim == 0 {
                // Copy from input shape
                if i < input_shape.len() {
                    output_shape.push(input_shape[i]);
                } else {
                    return Err(anyhow::anyhow!(
                        "Reshape: target shape dim {} is 0 but input rank is {}",
                        i, input_shape.len()
                    ));
                }
            } else if dim == -1 {
                // Infer this dimension
                if infer_idx.is_some() {
                    return Err(anyhow::anyhow!(
                        "Reshape: at most one dimension can be -1"
                    ));
                }
                infer_idx = Some(i);
                output_shape.push(0); // placeholder
            } else if dim > 0 {
                output_shape.push(dim as usize);
            } else {
                return Err(anyhow::anyhow!(
                    "Reshape: invalid dimension value {} at index {}",
                    dim, i
                ));
            }
        }

        // Second pass: infer the -1 dimension if present
        if let Some(idx) = infer_idx {
            let known_size: usize = output_shape.iter()
                .filter(|&&d| d != 0)
                .product();
            
            if known_size == 0 {
                return Err(anyhow::anyhow!(
                    "Reshape: cannot infer dimension when other dimensions are 0"
                ));
            }
            
            if input_size % known_size != 0 {
                return Err(anyhow::anyhow!(
                    "Reshape: input size {} is not divisible by known dimensions size {}",
                    input_size, known_size
                ));
            }
            
            output_shape[idx] = input_size / known_size;
        }

        // Verify total size matches
        let output_size: usize = output_shape.iter().product();
        if output_size != input_size {
            return Err(anyhow::anyhow!(
                "Reshape: input size {} != output size {}",
                input_size, output_size
            ));
        }

        Ok(output_shape)
    }
}

impl Operator for Reshape {
    fn run(&self, inputs: &[&Tensor], _node: &NodeProto) -> anyhow::Result<Tensor> {
        if inputs.len() < 2 {
            return Err(anyhow::anyhow!("Reshape: expected 2 inputs (data, shape), got {}", inputs.len()));
        }

        let data = inputs[0];
        let shape_tensor = inputs[1];

        // Extract target shape from the shape tensor (should be 1D int64)
        let shape_data = shape_tensor.data();
        let target_shape: Vec<i64> = shape_data.iter()
            .map(|&f| f as i64)
            .collect();

        // Compute output shape
        let output_shape = Self::compute_shape(data.shape(), &target_shape)?;

        // Reshape is just a view change - data remains the same
        let data_vec = data.data().to_vec();
        
        Ok(Tensor::new(data_vec, output_shape))
    }
}

