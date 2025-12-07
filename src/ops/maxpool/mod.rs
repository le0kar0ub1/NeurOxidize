//! MaxPool operator implementation (2D max pooling)

use crate::ops::operator::Operator;
use crate::tensor::Tensor;
use crate::onnx::onnx_proto::NodeProto;

pub struct MaxPool;

impl MaxPool {
    /// Extract an i64 attribute from the node
    fn get_int_attr(node: &NodeProto, name: &str, default: i64) -> i64 {
        node.attribute.iter()
            .find(|a| a.name == name)
            .map(|a| a.i)
            .unwrap_or(default)
    }

    /// Extract a list of i64 attributes from the node
    fn get_ints_attr(node: &NodeProto, name: &str) -> Vec<i64> {
        node.attribute.iter()
            .find(|a| a.name == name)
            .map(|a| a.ints.clone())
            .unwrap_or_default()
    }

    /// Extract a string attribute from the node
    fn get_string_attr(node: &NodeProto, name: &str) -> String {
        node.attribute.iter()
            .find(|a| a.name == name)
            .map(|a| String::from_utf8_lossy(&a.s).to_string())
            .unwrap_or_default()
    }

    /// Compute padding based on auto_pad setting
    fn compute_auto_pad(
        auto_pad: &str,
        input_h: usize,
        input_w: usize,
        kernel_h: usize,
        kernel_w: usize,
        stride_h: usize,
        stride_w: usize,
        dilation_h: usize,
        dilation_w: usize,
    ) -> (usize, usize, usize, usize) {
        match auto_pad {
            "SAME_UPPER" | "SAME_LOWER" => {
                let effective_kh = (kernel_h - 1) * dilation_h + 1;
                let effective_kw = (kernel_w - 1) * dilation_w + 1;

                let out_h = (input_h + stride_h - 1) / stride_h;
                let out_w = (input_w + stride_w - 1) / stride_w;

                let pad_h = ((out_h - 1) * stride_h + effective_kh).saturating_sub(input_h);
                let pad_w = ((out_w - 1) * stride_w + effective_kw).saturating_sub(input_w);

                if auto_pad == "SAME_UPPER" {
                    (pad_h / 2, pad_w / 2, (pad_h + 1) / 2, (pad_w + 1) / 2)
                } else {
                    ((pad_h + 1) / 2, (pad_w + 1) / 2, pad_h / 2, pad_w / 2)
                }
            }
            "VALID" => (0, 0, 0, 0),
            _ => (0, 0, 0, 0),
        }
    }
}

impl Operator for MaxPool {
    fn run(&self, inputs: &[&Tensor], node: &NodeProto) -> anyhow::Result<Tensor> {
        // Input X: (N, C, H, W)
        let x = inputs[0];
        let x_shape = x.shape();

        if x_shape.len() != 4 {
            return Err(anyhow::anyhow!("MaxPool: only 2D pooling (4D tensors) supported"));
        }

        let batch = x_shape[0];
        let channels = x_shape[1];
        let in_h = x_shape[2];
        let in_w = x_shape[3];

        // Parse attributes
        let kernel_shape = Self::get_ints_attr(node, "kernel_shape");
        let strides = Self::get_ints_attr(node, "strides");
        let pads = Self::get_ints_attr(node, "pads");
        let dilations = Self::get_ints_attr(node, "dilations");
        let auto_pad = Self::get_string_attr(node, "auto_pad");
        let ceil_mode = Self::get_int_attr(node, "ceil_mode", 0);

        let kernel_h = kernel_shape.first().copied().unwrap_or(2) as usize;
        let kernel_w = kernel_shape.get(1).copied().unwrap_or(kernel_h as i64) as usize;

        let stride_h = strides.first().copied().unwrap_or(1) as usize;
        let stride_w = strides.get(1).copied().unwrap_or(stride_h as i64) as usize;

        let dilation_h = dilations.first().copied().unwrap_or(1) as usize;
        let dilation_w = dilations.get(1).copied().unwrap_or(dilation_h as i64) as usize;

        // Compute padding
        let (pad_top, pad_left, pad_bottom, pad_right) = if !auto_pad.is_empty() && auto_pad != "NOTSET" {
            Self::compute_auto_pad(&auto_pad, in_h, in_w, kernel_h, kernel_w, stride_h, stride_w, dilation_h, dilation_w)
        } else if pads.len() >= 4 {
            (pads[0] as usize, pads[1] as usize, pads[2] as usize, pads[3] as usize)
        } else {
            (0, 0, 0, 0)
        };

        // Compute output dimensions
        let effective_kh = (kernel_h - 1) * dilation_h + 1;
        let effective_kw = (kernel_w - 1) * dilation_w + 1;

        let out_h = if ceil_mode != 0 {
            ((in_h + pad_top + pad_bottom - effective_kh) as f32 / stride_h as f32).ceil() as usize + 1
        } else {
            (in_h + pad_top + pad_bottom - effective_kh) / stride_h + 1
        };

        let out_w = if ceil_mode != 0 {
            ((in_w + pad_left + pad_right - effective_kw) as f32 / stride_w as f32).ceil() as usize + 1
        } else {
            (in_w + pad_left + pad_right - effective_kw) / stride_w + 1
        };

        // Allocate output
        let mut output = vec![f32::NEG_INFINITY; batch * channels * out_h * out_w];
        let x_data = x.data();

        // Perform max pooling
        for n in 0..batch {
            for c in 0..channels {
                for oh in 0..out_h {
                    for ow in 0..out_w {
                        let mut max_val = f32::NEG_INFINITY;

                        for kh in 0..kernel_h {
                            for kw in 0..kernel_w {
                                let ih = (oh * stride_h + kh * dilation_h) as isize - pad_top as isize;
                                let iw = (ow * stride_w + kw * dilation_w) as isize - pad_left as isize;

                                if ih >= 0 && ih < in_h as isize && iw >= 0 && iw < in_w as isize {
                                    let ih = ih as usize;
                                    let iw = iw as usize;

                                    let x_idx = n * channels * in_h * in_w
                                        + c * in_h * in_w
                                        + ih * in_w
                                        + iw;

                                    max_val = max_val.max(x_data[x_idx]);
                                }
                            }
                        }

                        let out_idx = n * channels * out_h * out_w
                            + c * out_h * out_w
                            + oh * out_w
                            + ow;
                        output[out_idx] = max_val;
                    }
                }
            }
        }

        Ok(Tensor::new(output, vec![batch, channels, out_h, out_w]))
    }
}

