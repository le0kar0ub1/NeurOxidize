// https://github.com/onnx/models/tree/main/validated/vision/classification/mnist
use neuroxyde::loader::ModelLoader;
use neuroxyde::graph::Graph;
use neuroxyde::runtime::InferenceSession;
use neuroxyde::tensor::Tensor;

use std::fs::File;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use arrow::array::{Array, StructArray, BinaryArray, Int64Array};

/// A single MNIST sample: image tensor and label
pub struct MnistSample {
    pub image: Tensor,  // Shape: [1, 1, 28, 28]
    pub label: i64,
}

/// Load MNIST data from a parquet file
/// The parquet has columns: image (struct with 'bytes' field containing PNG), label (int)
fn load_mnist_from_parquet(path: &str) -> Result<Vec<MnistSample>, Box<dyn std::error::Error>> {
    let file = File::open(path)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let reader = builder.build()?;

    let mut samples = Vec::new();

    for batch_result in reader {
        let batch = batch_result?;
        
        // Get the 'image' column (struct with 'bytes' field)
        let image_col = batch.column_by_name("image")
            .ok_or("Missing 'image' column")?;
        let image_struct = image_col.as_any()
            .downcast_ref::<StructArray>()
            .ok_or("'image' column is not a struct")?;
        
        // Get the 'bytes' field from the struct
        let bytes_col = image_struct.column_by_name("bytes")
            .ok_or("Missing 'bytes' field in image struct")?;
        let bytes_array = bytes_col.as_any()
            .downcast_ref::<BinaryArray>()
            .ok_or("'bytes' field is not binary")?;

        // Get the 'label' column
        let label_col = batch.column_by_name("label")
            .ok_or("Missing 'label' column")?;
        let label_array = label_col.as_any()
            .downcast_ref::<Int64Array>()
            .ok_or("'label' column is not int64")?;

        // Process each row
        for i in 0..batch.num_rows() {
            let png_bytes = bytes_array.value(i);
            let label = label_array.value(i);

            // Decode PNG to grayscale image
            let img = image::load_from_memory_with_format(png_bytes, image::ImageFormat::Png)?
                .into_luma8();

            // Convert to f32 tensor, normalized to [0, 1]
            let (width, height) = img.dimensions();
            let data: Vec<f32> = img.into_raw()
                .iter()
                .map(|&p| p as f32 / 255.0)
                .collect();

            // Shape: [1, 1, H, W] for batch=1, channels=1
            let tensor = Tensor::new(data, vec![1, 1, height as usize, width as usize]);

            samples.push(MnistSample { image: tensor, label });
        }
    }

    Ok(samples)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        panic!("Usage: mnist_infer <model_path> [<parquet_path>]");
    }
    let model_path = &args[1];
    let parquet_path = if args.len() > 2 {
        &args[2]
    } else {
        "examples/mnist/data/mini.parquet"
    };

    // Load model
    let model = ModelLoader::load_from_file(model_path)?;
    let graph = Graph::from_model(&model)?;
    let session = InferenceSession::new(graph)?;

    // Load MNIST data
    println!("Loading MNIST data from {}...", parquet_path);
    let samples = load_mnist_from_parquet(parquet_path)?;
    println!("Loaded {} samples", samples.len());

    // Run inference on first few samples
    let num_test = 1000.min(samples.len());
    let mut correct = 0;

    for sample in samples.iter().take(num_test) {
        let input = vec![sample.image.clone()];
        let outputs = session.run(&input)?;

        println!("Outputs: {:?}", outputs);
        // Get predicted class (argmax of output)
        let output_data = outputs[0].data();
        let predicted = output_data.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(idx, _)| idx).unwrap();

        let is_correct = predicted as i64 == sample.label;
        if is_correct {
            correct += 1;
        }
        println!("Label: {}, Predicted: {}, {}", 
            sample.label, predicted, if is_correct { "✓" } else { "✗" });
    }

    println!("\nAccuracy: {}/{} ({:.1}%)", correct, num_test, 100.0 * correct as f32 / num_test as f32);

    Ok(())
}
