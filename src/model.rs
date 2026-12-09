use burn::Tensor;
use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig, ConvTranspose2d, ConvTranspose2dConfig};
use burn::nn::{BatchNorm, BatchNormConfig, PaddingConfig2d, Relu};
use burn::tensor::Device;

use crate::resnet18_backbone::Model as ResNet18Backbone;

#[derive(Module, Debug)]
pub struct LogDetector {
    pub backbone: ResNet18Backbone,
    pub up16_to_32: ConvTranspose2d,
    pub proj32: Conv2d,
    pub head_conv: Conv2d,
    pub head_bn: BatchNorm,
    pub head_out: Conv2d,
    pub relu: Relu,
}

impl LogDetector {
    pub fn new(device: &Device) -> Self {
        let bpk_path = concat!(env!("OUT_DIR"), "/model/resnet18.bpk");
        let backbone = ResNet18Backbone::from_file(bpk_path, device);

        let up16_to_32 = ConvTranspose2dConfig::new([512, 128], [2, 2])
            .with_stride([2, 2])
            .init(device);
        let proj32 = Conv2dConfig::new([256, 128], [1, 1]).init(device);
        let head_conv = Conv2dConfig::new([128, 128], [3, 3])
            .with_padding(PaddingConfig2d::Same)
            .init(device);
        let head_bn = BatchNormConfig::new(128).init(device);
        let head_out = Conv2dConfig::new([128, 5], [1, 1]).init(device);

        Self {
            backbone,
            up16_to_32,
            proj32,
            head_conv,
            head_bn,
            head_out,
            relu: Relu::new(),
        }
    }

    pub fn forward(&self, images: Tensor<4>) -> Tensor<4> {
        let (feat32, feat16) = self.backbone.forward(images);
        let fused32 = self
            .relu
            .forward(self.up16_to_32.forward(feat16) + self.proj32.forward(feat32));
        let x = self
            .relu
            .forward(self.head_bn.forward(self.head_conv.forward(fused32)));
        self.head_out.forward(x)
    }
}
