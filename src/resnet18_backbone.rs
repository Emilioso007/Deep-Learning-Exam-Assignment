// Generated from ONNX "assets/resnet18.onnx" by burn-onnx
extern crate alloc;
use burn::nn::BatchNorm;
use burn::nn::BatchNormConfig;
use burn::nn::PaddingConfig2d;
use burn::nn::conv::Conv2d;
use burn::nn::conv::Conv2dConfig;
use burn::nn::pool::MaxPool2d;
use burn::nn::pool::MaxPool2dConfig;
use burn::prelude::*;
use burn::tensor::Bytes;
use burn_store::BurnpackStore;
use burn_store::ModuleSnapshot;

#[derive(Module, Debug)]
pub struct Model {
    conv2d1: Conv2d,
    batchnormalization1: BatchNorm,
    maxpool2d1: MaxPool2d,
    conv2d2: Conv2d,
    batchnormalization2: BatchNorm,
    conv2d3: Conv2d,
    batchnormalization3: BatchNorm,
    conv2d4: Conv2d,
    batchnormalization4: BatchNorm,
    conv2d5: Conv2d,
    batchnormalization5: BatchNorm,
    conv2d6: Conv2d,
    batchnormalization6: BatchNorm,
    conv2d7: Conv2d,
    batchnormalization7: BatchNorm,
    conv2d8: Conv2d,
    batchnormalization8: BatchNorm,
    conv2d9: Conv2d,
    batchnormalization9: BatchNorm,
    conv2d10: Conv2d,
    batchnormalization10: BatchNorm,
    conv2d11: Conv2d,
    batchnormalization11: BatchNorm,
    conv2d12: Conv2d,
    batchnormalization12: BatchNorm,
    conv2d13: Conv2d,
    batchnormalization13: BatchNorm,
    conv2d14: Conv2d,
    batchnormalization14: BatchNorm,
    conv2d15: Conv2d,
    batchnormalization15: BatchNorm,
    conv2d16: Conv2d,
    batchnormalization16: BatchNorm,
    conv2d17: Conv2d,
    batchnormalization17: BatchNorm,
    conv2d18: Conv2d,
    batchnormalization18: BatchNorm,
    conv2d19: Conv2d,
    batchnormalization19: BatchNorm,
    conv2d20: Conv2d,
    batchnormalization20: BatchNorm,
    #[module(skip)]
    device: Device,
}

extern crate std;

impl Default for Model {
    fn default() -> Self {
        Self::from_file(
            concat!(env!("OUT_DIR"), "/model/resnet18.bpk"),
            &Default::default(),
        )
    }
}

impl Model {
    /// Load model weights from a burnpack file.
    pub fn from_file<P: AsRef<std::path::Path>>(file: P, device: &Device) -> Self {
        let mut model = Self::new(device);
        let mut store = BurnpackStore::from_file(&file);
        model.load_from(&mut store).unwrap_or_else(|e| {
            panic!(
                "Failed to load burnpack file {}: {e}",
                file.as_ref().display()
            )
        });
        model
    }

    /// Load model weights from in-memory bytes.
    ///
    /// The bytes must be the contents of a `.bpk` file.
    pub fn from_bytes(bytes: Bytes, device: &Device) -> Self {
        let mut model = Self::new(device);
        let mut store = BurnpackStore::from_bytes(Some(bytes));
        model
            .load_from(&mut store)
            .unwrap_or_else(|e| panic!("Failed to load burnpack bytes: {e}"));
        model
    }
}

impl Model {
    #[allow(unused_variables)]
    pub fn new(device: &Device) -> Self {
        let conv2d1 = Conv2dConfig::new([3, 64], [7, 7])
            .with_stride([2, 2])
            .with_padding(PaddingConfig2d::Explicit(3, 3, 3, 3))
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(false)
            .init(device);
        let batchnormalization1 = BatchNormConfig::new(64)
            .with_epsilon(0.000009999999747378752f64)
            .with_momentum(0.8999999761581421f64)
            .init(device);
        let maxpool2d1 = MaxPool2dConfig::new([3, 3])
            .with_strides([2, 2])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_ceil_mode(false)
            .init();
        let conv2d2 = Conv2dConfig::new([64, 64], [3, 3])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(false)
            .init(device);
        let batchnormalization2 = BatchNormConfig::new(64)
            .with_epsilon(0.000009999999747378752f64)
            .with_momentum(0.8999999761581421f64)
            .init(device);
        let conv2d3 = Conv2dConfig::new([64, 64], [3, 3])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(false)
            .init(device);
        let batchnormalization3 = BatchNormConfig::new(64)
            .with_epsilon(0.000009999999747378752f64)
            .with_momentum(0.8999999761581421f64)
            .init(device);
        let conv2d4 = Conv2dConfig::new([64, 64], [3, 3])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(false)
            .init(device);
        let batchnormalization4 = BatchNormConfig::new(64)
            .with_epsilon(0.000009999999747378752f64)
            .with_momentum(0.8999999761581421f64)
            .init(device);
        let conv2d5 = Conv2dConfig::new([64, 64], [3, 3])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(false)
            .init(device);
        let batchnormalization5 = BatchNormConfig::new(64)
            .with_epsilon(0.000009999999747378752f64)
            .with_momentum(0.8999999761581421f64)
            .init(device);
        let conv2d6 = Conv2dConfig::new([64, 128], [1, 1])
            .with_stride([2, 2])
            .with_padding(PaddingConfig2d::Valid)
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(false)
            .init(device);
        let batchnormalization6 = BatchNormConfig::new(128)
            .with_epsilon(0.000009999999747378752f64)
            .with_momentum(0.8999999761581421f64)
            .init(device);
        let conv2d7 = Conv2dConfig::new([64, 128], [3, 3])
            .with_stride([2, 2])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(false)
            .init(device);
        let batchnormalization7 = BatchNormConfig::new(128)
            .with_epsilon(0.000009999999747378752f64)
            .with_momentum(0.8999999761581421f64)
            .init(device);
        let conv2d8 = Conv2dConfig::new([128, 128], [3, 3])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(false)
            .init(device);
        let batchnormalization8 = BatchNormConfig::new(128)
            .with_epsilon(0.000009999999747378752f64)
            .with_momentum(0.8999999761581421f64)
            .init(device);
        let conv2d9 = Conv2dConfig::new([128, 128], [3, 3])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(false)
            .init(device);
        let batchnormalization9 = BatchNormConfig::new(128)
            .with_epsilon(0.000009999999747378752f64)
            .with_momentum(0.8999999761581421f64)
            .init(device);
        let conv2d10 = Conv2dConfig::new([128, 128], [3, 3])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(false)
            .init(device);
        let batchnormalization10 = BatchNormConfig::new(128)
            .with_epsilon(0.000009999999747378752f64)
            .with_momentum(0.8999999761581421f64)
            .init(device);
        let conv2d11 = Conv2dConfig::new([128, 256], [1, 1])
            .with_stride([2, 2])
            .with_padding(PaddingConfig2d::Valid)
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(false)
            .init(device);
        let batchnormalization11 = BatchNormConfig::new(256)
            .with_epsilon(0.000009999999747378752f64)
            .with_momentum(0.8999999761581421f64)
            .init(device);
        let conv2d12 = Conv2dConfig::new([128, 256], [3, 3])
            .with_stride([2, 2])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(false)
            .init(device);
        let batchnormalization12 = BatchNormConfig::new(256)
            .with_epsilon(0.000009999999747378752f64)
            .with_momentum(0.8999999761581421f64)
            .init(device);
        let conv2d13 = Conv2dConfig::new([256, 256], [3, 3])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(false)
            .init(device);
        let batchnormalization13 = BatchNormConfig::new(256)
            .with_epsilon(0.000009999999747378752f64)
            .with_momentum(0.8999999761581421f64)
            .init(device);
        let conv2d14 = Conv2dConfig::new([256, 256], [3, 3])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(false)
            .init(device);
        let batchnormalization14 = BatchNormConfig::new(256)
            .with_epsilon(0.000009999999747378752f64)
            .with_momentum(0.8999999761581421f64)
            .init(device);
        let conv2d15 = Conv2dConfig::new([256, 256], [3, 3])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(false)
            .init(device);
        let batchnormalization15 = BatchNormConfig::new(256)
            .with_epsilon(0.000009999999747378752f64)
            .with_momentum(0.8999999761581421f64)
            .init(device);
        let conv2d16 = Conv2dConfig::new([256, 512], [1, 1])
            .with_stride([2, 2])
            .with_padding(PaddingConfig2d::Valid)
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(false)
            .init(device);
        let batchnormalization16 = BatchNormConfig::new(512)
            .with_epsilon(0.000009999999747378752f64)
            .with_momentum(0.8999999761581421f64)
            .init(device);
        let conv2d17 = Conv2dConfig::new([256, 512], [3, 3])
            .with_stride([2, 2])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(false)
            .init(device);
        let batchnormalization17 = BatchNormConfig::new(512)
            .with_epsilon(0.000009999999747378752f64)
            .with_momentum(0.8999999761581421f64)
            .init(device);
        let conv2d18 = Conv2dConfig::new([512, 512], [3, 3])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(false)
            .init(device);
        let batchnormalization18 = BatchNormConfig::new(512)
            .with_epsilon(0.000009999999747378752f64)
            .with_momentum(0.8999999761581421f64)
            .init(device);
        let conv2d19 = Conv2dConfig::new([512, 512], [3, 3])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(false)
            .init(device);
        let batchnormalization19 = BatchNormConfig::new(512)
            .with_epsilon(0.000009999999747378752f64)
            .with_momentum(0.8999999761581421f64)
            .init(device);
        let conv2d20 = Conv2dConfig::new([512, 512], [3, 3])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(false)
            .init(device);
        let batchnormalization20 = BatchNormConfig::new(512)
            .with_epsilon(0.000009999999747378752f64)
            .with_momentum(0.8999999761581421f64)
            .init(device);
        Self {
            conv2d1,
            batchnormalization1,
            maxpool2d1,
            conv2d2,
            batchnormalization2,
            conv2d3,
            batchnormalization3,
            conv2d4,
            batchnormalization4,
            conv2d5,
            batchnormalization5,
            conv2d6,
            batchnormalization6,
            conv2d7,
            batchnormalization7,
            conv2d8,
            batchnormalization8,
            conv2d9,
            batchnormalization9,
            conv2d10,
            batchnormalization10,
            conv2d11,
            batchnormalization11,
            conv2d12,
            batchnormalization12,
            conv2d13,
            batchnormalization13,
            conv2d14,
            batchnormalization14,
            conv2d15,
            batchnormalization15,
            conv2d16,
            batchnormalization16,
            conv2d17,
            batchnormalization17,
            conv2d18,
            batchnormalization18,
            conv2d19,
            batchnormalization19,
            conv2d20,
            batchnormalization20,
            device: device.clone(),
        }
    }

    #[allow(clippy::let_and_return, clippy::approx_constant)]
    pub fn forward(&self, data: Tensor<4>) -> (Tensor<4>, Tensor<4>) {
        let conv2d1_out1 = self.conv2d1.forward(data);
        let batchnormalization1_out1 = self.batchnormalization1.forward(conv2d1_out1);
        let relu1_out1 = burn::tensor::activation::relu(batchnormalization1_out1);
        let maxpool2d1_out1 = self.maxpool2d1.forward(relu1_out1);
        let conv2d2_out1 = self.conv2d2.forward(maxpool2d1_out1.clone());
        let batchnormalization2_out1 = self.batchnormalization2.forward(conv2d2_out1);
        let relu2_out1 = burn::tensor::activation::relu(batchnormalization2_out1);
        let conv2d3_out1 = self.conv2d3.forward(relu2_out1);
        let batchnormalization3_out1 = self.batchnormalization3.forward(conv2d3_out1);
        let add1_out1 = maxpool2d1_out1.add(batchnormalization3_out1);
        let relu3_out1 = burn::tensor::activation::relu(add1_out1);
        let conv2d4_out1 = self.conv2d4.forward(relu3_out1.clone());
        let batchnormalization4_out1 = self.batchnormalization4.forward(conv2d4_out1);
        let relu4_out1 = burn::tensor::activation::relu(batchnormalization4_out1);
        let conv2d5_out1 = self.conv2d5.forward(relu4_out1);
        let batchnormalization5_out1 = self.batchnormalization5.forward(conv2d5_out1);
        let add2_out1 = relu3_out1.add(batchnormalization5_out1);
        let relu5_out1 = burn::tensor::activation::relu(add2_out1);
        let conv2d6_out1 = self.conv2d6.forward(relu5_out1.clone());
        let batchnormalization6_out1 = self.batchnormalization6.forward(conv2d6_out1);
        let conv2d7_out1 = self.conv2d7.forward(relu5_out1);
        let batchnormalization7_out1 = self.batchnormalization7.forward(conv2d7_out1);
        let relu6_out1 = burn::tensor::activation::relu(batchnormalization7_out1);
        let conv2d8_out1 = self.conv2d8.forward(relu6_out1);
        let batchnormalization8_out1 = self.batchnormalization8.forward(conv2d8_out1);
        let add3_out1 = batchnormalization6_out1.add(batchnormalization8_out1);
        let relu7_out1 = burn::tensor::activation::relu(add3_out1);
        let conv2d9_out1 = self.conv2d9.forward(relu7_out1.clone());
        let batchnormalization9_out1 = self.batchnormalization9.forward(conv2d9_out1);
        let relu8_out1 = burn::tensor::activation::relu(batchnormalization9_out1);
        let conv2d10_out1 = self.conv2d10.forward(relu8_out1);
        let batchnormalization10_out1 = self.batchnormalization10.forward(conv2d10_out1);
        let add4_out1 = relu7_out1.add(batchnormalization10_out1);
        let relu9_out1 = burn::tensor::activation::relu(add4_out1);
        let conv2d11_out1 = self.conv2d11.forward(relu9_out1.clone());
        let batchnormalization11_out1 = self.batchnormalization11.forward(conv2d11_out1);
        let conv2d12_out1 = self.conv2d12.forward(relu9_out1);
        let batchnormalization12_out1 = self.batchnormalization12.forward(conv2d12_out1);
        let relu10_out1 = burn::tensor::activation::relu(batchnormalization12_out1);
        let conv2d13_out1 = self.conv2d13.forward(relu10_out1);
        let batchnormalization13_out1 = self.batchnormalization13.forward(conv2d13_out1);
        let add5_out1 = batchnormalization11_out1.add(batchnormalization13_out1);
        let relu11_out1 = burn::tensor::activation::relu(add5_out1);
        let conv2d14_out1 = self.conv2d14.forward(relu11_out1.clone());
        let batchnormalization14_out1 = self.batchnormalization14.forward(conv2d14_out1);
        let relu12_out1 = burn::tensor::activation::relu(batchnormalization14_out1);
        let conv2d15_out1 = self.conv2d15.forward(relu12_out1);
        let batchnormalization15_out1 = self.batchnormalization15.forward(conv2d15_out1);
        let add6_out1 = relu11_out1.add(batchnormalization15_out1);
        let relu13_out1 = burn::tensor::activation::relu(add6_out1);
        let conv2d16_out1 = self.conv2d16.forward(relu13_out1.clone());
        let batchnormalization16_out1 = self.batchnormalization16.forward(conv2d16_out1);
        let conv2d17_out1 = self.conv2d17.forward(relu13_out1.clone());
        let batchnormalization17_out1 = self.batchnormalization17.forward(conv2d17_out1);
        let relu14_out1 = burn::tensor::activation::relu(batchnormalization17_out1);
        let conv2d18_out1 = self.conv2d18.forward(relu14_out1);
        let batchnormalization18_out1 = self.batchnormalization18.forward(conv2d18_out1);
        let add7_out1 = batchnormalization16_out1.add(batchnormalization18_out1);
        let relu15_out1 = burn::tensor::activation::relu(add7_out1);
        let conv2d19_out1 = self.conv2d19.forward(relu15_out1.clone());
        let batchnormalization19_out1 = self.batchnormalization19.forward(conv2d19_out1);
        let relu16_out1 = burn::tensor::activation::relu(batchnormalization19_out1);
        let conv2d20_out1 = self.conv2d20.forward(relu16_out1);
        let batchnormalization20_out1 = self.batchnormalization20.forward(conv2d20_out1);
        let add8_out1 = relu15_out1.add(batchnormalization20_out1);
        let relu17_out1 = burn::tensor::activation::relu(add8_out1);
        (relu13_out1, relu17_out1)
    }
}
