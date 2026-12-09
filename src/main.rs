pub mod dataset;

use crate::dataset::{TimberDataset, save_debug_visualization};
use burn::data::dataloader::Dataset;
use std::path::Path;

fn main() {
    let (train, val, test) = TimberDataset::splits(Path::new("data"), 42);
    println!(
        "Splits -> train: {}, val: {}, test: {}",
        train.len(),
        val.len(),
        test.len()
    );

    for i in 0..3 {
        if let Ok(item) = train.get(i) {
            save_debug_visualization(&item, Path::new(&format!("debug_out/sample_{i}.png")));
        }
    }
}
