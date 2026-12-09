pub mod dataset;
pub mod model;
pub mod resnet18_backbone;
pub mod train;
pub mod eval;

use crate::dataset::TimberDataset;
use burn::backend::{Autodiff, Wgpu};
use std::path::Path;

type Backend = Autodiff<Wgpu>;

fn main() {
    let device = Default::default();
    let (_train_ds, _val_ds, test_ds) = TimberDataset::splits(Path::new("data"), 42);
    //train::train::<Backend>(train_ds, val_ds, &device, 50);
    eval::evaluate(test_ds, &device)
}
