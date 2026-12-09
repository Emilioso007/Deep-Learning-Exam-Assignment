use crate::dataset::{TimberBatcher, TimberDataset};
use crate::model::LogDetector;
use burn::Tensor;
use burn::backend::AutodiffBackend;
use burn::data::dataloader::DataLoaderBuilder;
use burn::module::Module;
use burn::module::{ModuleMapper, Param};
use burn::optim::{AdamWConfig, GradientsParams};
use burn::tensor::Device;
use burn::tensor::activation::sigmoid;
use burn_store::{BurnpackStore, ModuleSnapshot};

struct EnableAutodiff;

impl ModuleMapper for EnableAutodiff {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        param.map(|t| t.autodiff().require_grad())
    }
}

struct DisableAutodiff;

impl ModuleMapper for DisableAutodiff {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        param.map(|t| t.detach())
    }
}

pub fn detection_loss(preds: Tensor<4>, targets: Tensor<4>) -> Tensor<1> {
    let [b, _, g1, g2] = preds.dims();

    let pred_obj = preds.clone().slice([0..b, 0..1, 0..g1, 0..g2]);
    let gt_obj = targets.clone().slice([0..b, 0..1, 0..g1, 0..g2]);

    let pos_weight = 10.0;
    let p = sigmoid(pred_obj).clamp(1e-6, 1.0 - 1e-6);
    let obj_loss = (gt_obj.clone() * p.clone().log() * (-pos_weight)
        - (gt_obj.clone().neg() + 1.0) * (p.neg() + 1.0).log())
    .mean();

    let pred_box = sigmoid(preds.slice([0..b, 1..5, 0..g1, 0..g2]));
    let gt_box = targets.slice([0..b, 1..5, 0..g1, 0..g2]);

    let diff_sq = (pred_box - gt_box).powf_scalar(2.0);
    let masked_box_loss = (diff_sq * gt_obj.clone()).sum() / (gt_obj.sum() + 1e-6);

    obj_loss + masked_box_loss * 5.0
}

pub fn train<B: AutodiffBackend>(
    train_ds: TimberDataset,
    val_ds: TimberDataset,
    device: &Device,
    epochs: usize,
) {
    let batch_size = 4;
    let lr = 1e-4;

    let train_loader = DataLoaderBuilder::new(TimberBatcher {
        img_size: 384,
        grid_size: 24,
        is_train: true,
    })
    .batch_size(batch_size)
    .shuffle(42)
    .build(train_ds);

    let val_loader = DataLoaderBuilder::new(TimberBatcher {
        img_size: 384,
        grid_size: 24,
        is_train: false,
    })
    .batch_size(batch_size)
    .build(val_ds);

    let mut model = LogDetector::new(device).map(&mut EnableAutodiff);
    let mut optim = AdamWConfig::new().init();
    let mut best_val_loss = f32::MAX;

    for epoch in 1..=epochs {
        let mut train_loss_sum = 0.0;
        let mut train_steps = 0;

        for batch in train_loader.iter().flatten() {
            let preds = model.forward(batch.images);
            let loss = detection_loss(preds, batch.targets);

            train_loss_sum += loss.clone().detach().into_scalar::<f32>();
            train_steps += 1;

            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            model = optim.step(lr, model, grads).map(&mut EnableAutodiff);
        }

        let val_model = model.clone().map(&mut DisableAutodiff);
        let mut val_loss_sum = 0.0;
        let mut val_steps = 0;

        for batch in val_loader.iter().flatten() {
            let preds = val_model.forward(batch.images);
            let loss = detection_loss(preds, batch.targets);
            val_loss_sum += loss.into_scalar::<f32>();
            val_steps += 1;
        }

        let avg_train = train_loss_sum / train_steps as f32;
        let avg_val = val_loss_sum / val_steps as f32;
        println!("Epoch {epoch:02}/{epochs} | Train Loss: {avg_train:.4} | Val Loss: {avg_val:.4}");

        if avg_val < best_val_loss {
            best_val_loss = avg_val;
            std::fs::remove_file("best_model.bpk").ok();
            let mut store = BurnpackStore::from_file("best_model.bpk");
            model
                .save_into(&mut store)
                .expect("Failed to save best model");
            println!("  -> Saved new best_model.bpk (Val Loss: {best_val_loss:.4})");
        }

        Device::sync(device).expect("Device sync failed!");
    }
}
