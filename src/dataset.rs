use burn::data::dataloader::batcher::Batcher;
use burn::data::dataset::{Dataset, DatasetError};
use burn::tensor::{Device, Tensor, TensorData};
use image::Rgb;
use image::imageops::FilterType;
use imageproc::drawing::draw_hollow_rect_mut;
use imageproc::rect::Rect;
use rand::{RngExt, SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::{fs, io};

#[derive(Deserialize)]
struct SuperviselyAnnotation {
    size: ImageSize,
    objects: Vec<SuperviselyObject>,
}

#[derive(Deserialize)]
struct ImageSize {
    height: u32,
    width: u32,
}

#[derive(Deserialize)]
struct SuperviselyObject {
    #[serde(rename = "geometryType")]
    geometry_type: String,
    points: Points,
}

#[derive(Deserialize)]
struct Points {
    exterior: Vec<[f32; 2]>,
}

#[derive(Clone, Debug)]
pub struct BoundingBox {
    pub x_min: f32,
    pub y_min: f32,
    pub x_max: f32,
    pub y_max: f32,
}

#[derive(Clone, Debug)]
pub struct TimberItem {
    pub image_path: PathBuf,
    pub boxes: Vec<BoundingBox>,
}

#[derive(Clone, Debug)]
pub struct TimberBatch {
    pub images: Tensor<4>,
    pub targets: Tensor<4>,
}

pub struct TimberDataset {
    items: Vec<TimberItem>,
}

impl TimberDataset {
    pub fn splits(root_dir: &Path, seed: u64) -> (Self, Self, Self) {
        let img_dir = root_dir.join("prescaled/img");
        let ann_dir = root_dir.join("prescaled/ann");

        let mut img_paths: Vec<PathBuf> = fs::read_dir(&img_dir)
            .expect("Failed to read prescaled/img directory")
            .filter_map(|e| e.ok().map(|entry| entry.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("png"))
            .collect();

        img_paths.sort();

        let mut rng = StdRng::seed_from_u64(seed);
        img_paths.shuffle(&mut rng);

        let items: Vec<TimberItem> = img_paths
            .into_iter()
            .map(|image_path| {
                let file_name = image_path.file_name().unwrap().to_str().unwrap();
                let ann_path = ann_dir.join(format!("{file_name}.json"));
                let json_str = fs::read_to_string(&ann_path)
                    .unwrap_or_else(|_| panic!("Missing annotation: {ann_path:?}"));
                let ann: SuperviselyAnnotation = serde_json::from_str(&json_str)
                    .unwrap_or_else(|_| panic!("Invalid JSON: {ann_path:?}"));

                let w = ann.size.width as f32;
                let h = ann.size.height as f32;

                let boxes = ann
                    .objects
                    .into_iter()
                    .filter(|obj| {
                        obj.geometry_type == "rectangle" && obj.points.exterior.len() >= 2
                    })
                    .map(|obj| {
                        let [x1, y1] = obj.points.exterior[0];
                        let [x2, y2] = obj.points.exterior[1];
                        BoundingBox {
                            x_min: (x1.min(x2) / w).clamp(0.0, 1.0),
                            y_min: (y1.min(y2) / h).clamp(0.0, 1.0),
                            x_max: (x1.max(x2) / w).clamp(0.0, 1.0),
                            y_max: (y1.max(y2) / h).clamp(0.0, 1.0),
                        }
                    })
                    .collect();

                TimberItem { image_path, boxes }
            })
            .collect();

        let total = items.len();
        let train_end = (total as f32 * 0.70).round() as usize;
        let val_end = train_end + (total as f32 * 0.15).round() as usize;

        let mut iter = items.into_iter();
        let train = iter.by_ref().take(train_end).collect();
        let val = iter.by_ref().take(val_end - train_end).collect();
        let test = iter.collect();

        (
            Self { items: train },
            Self { items: val },
            Self { items: test },
        )
    }
}

impl Dataset<TimberItem> for TimberDataset {
    fn get(&self, index: usize) -> Result<TimberItem, DatasetError> {
        self.items.get(index).cloned().ok_or_else(|| {
            DatasetError::new(io::Error::other(format!("Index {index} out of bounds")))
        })
    }

    fn len(&self) -> usize {
        self.items.len()
    }
}

pub struct TimberBatcher {
    pub img_size: u32,
    pub grid_size: usize,
    pub is_train: bool,
}

impl Batcher<TimberItem, TimberBatch> for TimberBatcher {
    fn batch(&self, items: Vec<TimberItem>, device: &Device) -> TimberBatch {
        let batch_size = items.len();
        let h = self.img_size as usize;
        let w = self.img_size as usize;
        let g = self.grid_size;

        let mean = [0.485f32, 0.456, 0.406];
        let std = [0.229f32, 0.224, 0.225];

        let mut img_buf = vec![0.0f32; batch_size * 3 * h * w];
        let mut target_buf = vec![0.0f32; batch_size * 5 * g * g];
        let mut rng = rand::rng();

        for (b, item) in items.into_iter().enumerate() {
            let mut img = image::open(&item.image_path)
                .expect("Failed to open image")
                .resize_exact(self.img_size, self.img_size, FilterType::Triangle)
                .to_rgb8();

            let mut boxes = item.boxes;

            if self.is_train && rng.random_bool(0.5) {
                image::imageops::flip_horizontal_in_place(&mut img);
                for bx in &mut boxes {
                    let old_min = bx.x_min;
                    bx.x_min = 1.0 - bx.x_max;
                    bx.x_max = 1.0 - old_min;
                }
            }

            for y in 0..h {
                for x in 0..w {
                    let pixel = img.get_pixel(x as u32, y as u32);
                    for c in 0..3 {
                        let val = (pixel[c] as f32 / 255.0 - mean[c]) / std[c];
                        let idx = ((b * 3 + c) * h + y) * w + x;
                        img_buf[idx] = val;
                    }
                }
            }

            for bx in boxes {
                let cx = 0.5 * (bx.x_min + bx.x_max);
                let cy = 0.5 * (bx.y_min + bx.y_max);
                let bw = bx.x_max - bx.x_min;
                let bh = bx.y_max - bx.y_min;

                let gx = ((cx * g as f32).floor() as usize).min(g - 1);
                let gy = ((cy * g as f32).floor() as usize).min(g - 1);
                let dx = cx * g as f32 - gx as f32;
                let dy = cy * g as f32 - gy as f32;

                let cell_idx = |ch: usize| ((b * 5 + ch) * g + gy) * g + gx;
                target_buf[cell_idx(0)] = 1.0;
                target_buf[cell_idx(1)] = dx;
                target_buf[cell_idx(2)] = dy;
                target_buf[cell_idx(3)] = bw;
                target_buf[cell_idx(4)] = bh;
            }
        }

        let images = Tensor::from_data(TensorData::new(img_buf, [batch_size, 3, h, w]), device);
        let targets = Tensor::from_data(TensorData::new(target_buf, [batch_size, 5, g, g]), device);

        TimberBatch { images, targets }
    }
}

pub fn save_debug_visualization(item: &TimberItem, out_path: &Path) {
    let mut img = image::open(&item.image_path)
        .expect("Failed to open image")
        .to_rgb8();
    let (w, h) = img.dimensions();

    for bx in &item.boxes {
        let x = (bx.x_min * w as f32).round() as i32;
        let y = (bx.y_min * h as f32).round() as i32;
        let bw = ((bx.x_max - bx.x_min) * w as f32).round().max(1.0) as u32;
        let bh = ((bx.y_max - bx.y_min) * h as f32).round().max(1.0) as u32;

        draw_hollow_rect_mut(&mut img, Rect::at(x, y).of_size(bw, bh), Rgb([0, 255, 0]));
    }

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).ok();
    }
    img.save(out_path).expect("Failed to save debug image");
}
