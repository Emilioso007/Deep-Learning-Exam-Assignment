use burn::module::Module;
use burn::Tensor;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{BatchNorm, BatchNormConfig, PaddingConfig2d, Relu};
use burn::tensor::Device;

use crate::resnet18_backbone::Model as ResNet18Backbone;

#[derive(Module, Debug)]
pub struct LogDetector {
    pub backbone: ResNet18Backbone,
    pub head_conv: Conv2d,
    pub head_bn: BatchNorm,
    pub head_out: Conv2d,
    pub relu: Relu,
}

impl LogDetector {
    pub fn new(device: &Device) -> Self {
        let bpk_path = concat!(env!("OUT_DIR"), "/model/resnet18.bpk");
        let backbone = ResNet18Backbone::from_file(bpk_path, device);

        let head_conv = Conv2dConfig::new([512, 256], [3, 3])
            .with_padding(PaddingConfig2d::Same)
            .init(device);
        let head_bn = BatchNormConfig::new(256).init(device);
        let head_out = Conv2dConfig::new([256, 5], [1, 1]).init(device);

        Self {
            backbone,
            head_conv,
            head_bn,
            head_out,
            relu: Relu::new(),
        }
    }

    pub fn forward(&self, images: Tensor<4>) -> Tensor<4> {
        let feat = self.backbone.forward(images);
        let x = self
            .relu
            .forward(self.head_bn.forward(self.head_conv.forward(feat)));
        self.head_out.forward(x)
    }
}
