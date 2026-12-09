use burn::prelude::*;

fn main() {
    let device = Device::wgpu(Default::default());

    let tensor_1 = Tensor::<2>::from_data([[2., 3.], [4., 5.]], &device);
    let tensor_2 = Tensor::<2>::ones_like(&tensor_1);

    println!("{}", tensor_1 + tensor_2);
}
