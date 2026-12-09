use crate::dataset::{TimberBatcher, TimberDataset};
use crate::model::LogDetector;
use burn::Tensor;
use burn::data::dataset::Dataset;
use burn::tensor::Device;
use burn_store::{BurnpackStore, ModuleSnapshot};
use image::{Rgb, RgbImage};
use std::fs;
use std::path::Path;
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct BBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub score: f32,
}

impl BBox {
    pub fn from_cxcywh(cx: f32, cy: f32, w: f32, h: f32, score: f32) -> Self {
        Self {
            x1: (cx - w * 0.5).clamp(0.0, 1.0),
            y1: (cy - h * 0.5).clamp(0.0, 1.0),
            x2: (cx + w * 0.5).clamp(0.0, 1.0),
            y2: (cy + h * 0.5).clamp(0.0, 1.0),
            score,
        }
    }

    pub fn iou(&self, other: &Self) -> f32 {
        let ix1 = self.x1.max(other.x1);
        let iy1 = self.y1.max(other.y1);
        let ix2 = self.x2.min(other.x2);
        let iy2 = self.y2.min(other.y2);

        let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
        let area_a = (self.x2 - self.x1).max(0.0) * (self.y2 - self.y1).max(0.0);
        let area_b = (other.x2 - other.x1).max(0.0) * (other.y2 - other.y1).max(0.0);

        inter / (area_a + area_b - inter + 1e-6)
    }
}

pub fn decode_and_nms(preds: Tensor<4>, conf_thresh: f32, nms_iou_thresh: f32) -> Vec<BBox> {
    let [_, _, gh, gw] = preds.dims();
    let data = preds.into_data().try_to_vec::<f32>().unwrap();
    let stride = gh * gw;

    let mut candidates = Vec::new();
    for gy in 0..gh {
        for gx in 0..gw {
            let idx = gy * gw + gx;
            let obj_logit = data[0 * stride + idx];
            let conf = 1.0 / (1.0 + (-obj_logit).exp());
            if conf < conf_thresh {
                continue;
            }
            let dx = 1.0 / (1.0 + (-data[1 * stride + idx]).exp());
            let dy = 1.0 / (1.0 + (-data[2 * stride + idx]).exp());
            let w = 1.0 / (1.0 + (-data[3 * stride + idx]).exp());
            let h = 1.0 / (1.0 + (-data[4 * stride + idx]).exp());

            let cx = (gx as f32 + dx) / gw as f32;
            let cy = (gy as f32 + dy) / gh as f32;
            candidates.push(BBox::from_cxcywh(cx, cy, w, h, conf));
        }
    }

    candidates.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());

    let mut kept: Vec<BBox> = Vec::new();
    for cand in candidates {
        if kept.iter().all(|k| k.iou(&cand) < nms_iou_thresh) {
            kept.push(cand);
        }
    }

    kept
}

pub fn decode_targets(targets: Tensor<4>) -> Vec<BBox> {
    let [_, _, gh, gw] = targets.dims();
    let data = targets.into_data().try_to_vec::<f32>().unwrap();
    let stride = gh * gw;

    let mut boxes = Vec::new();
    for gy in 0..gh {
        for gx in 0..gw {
            let idx = gy * gw + gx;
            if data[0 * stride + idx] > 0.5 {
                let dx = data[1 * stride + idx];
                let dy = data[2 * stride + idx];
                let w = data[3 * stride + idx];
                let h = data[4 * stride + idx];
                let cx = (gx as f32 + dx) / gw as f32;
                let cy = (gy as f32 + dy) / gh as f32;
                boxes.push(BBox::from_cxcywh(cx, cy, w, h, 1.0));
            }
        }
    }

    boxes
}

fn compute_ap(all_preds: &[Vec<BBox>], all_gts: &[Vec<BBox>], iou_thresh: f32) -> f32 {
    let total_gt: usize = all_gts.iter().map(|g| g.len()).sum();
    if total_gt == 0 {
        return 0.0;
    }

    let mut flat = Vec::new();
    for (img_idx, preds) in all_preds.iter().enumerate() {
        for p in preds {
            flat.push((img_idx, p.clone()));
        }
    }
    flat.sort_by(|a, b| b.1.score.partial_cmp(&a.1.score).unwrap());

    let mut matched: Vec<Vec<bool>> = all_gts.iter().map(|g| vec![false; g.len()]).collect();
    let mut tp = Vec::with_capacity(flat.len());
    let mut fp = Vec::with_capacity(flat.len());

    for (img_idx, pred) in flat {
        let mut best_iou = 0.0;
        let mut best_gt_idx = None;
        for (gt_idx, gt) in all_gts[img_idx].iter().enumerate() {
            let iou = pred.iou(gt);
            if iou > best_iou {
                best_iou = iou;
                best_gt_idx = Some(gt_idx);
            }
        }
        if best_iou >= iou_thresh {
            let g_idx = best_gt_idx.unwrap();
            if !matched[img_idx][g_idx] {
                matched[img_idx][g_idx] = true;
                tp.push(1.0);
                fp.push(0.0);
                continue;
            }
        }
        tp.push(0.0);
        fp.push(1.0);
    }

    let mut cum_tp = 0.0;
    let mut cum_fp = 0.0;
    let mut precisions = Vec::with_capacity(tp.len());
    let mut recalls = Vec::with_capacity(tp.len());

    for i in 0..tp.len() {
        cum_tp += tp[i];
        cum_fp += fp[i];
        recalls.push(cum_tp / total_gt as f32);
        precisions.push(cum_tp / (cum_tp + cum_fp));
    }

    let mut ap = 0.0;
    for step in 0..=100 {
        let r_thresh = step as f32 / 100.0;
        let max_p = recalls
            .iter()
            .zip(precisions.iter())
            .filter(|&(&r, _)| r >= r_thresh)
            .map(|(_, &p)| p)
            .fold(0.0f32, f32::max);
        ap += max_p / 101.0;
    }
    ap
}

fn draw_rect(img: &mut RgbImage, b: &BBox, color: Rgb<u8>) {
    let (w, h) = img.dimensions();
    let x1 = (b.x1 * w as f32) as u32;
    let y1 = (b.y1 * h as f32) as u32;
    let x2 = ((b.x2 * w as f32) as u32).min(w.saturating_sub(1));
    let y2 = ((b.y2 * h as f32) as u32).min(h.saturating_sub(1));

    for t in 0..2 {
        for x in x1..=x2 {
            if y1 + t < h {
                img.put_pixel(x, y1 + t, color);
            }
            if y2 >= t {
                img.put_pixel(x, y2 - t, color);
            }
        }
        for y in y1..=y2 {
            if x1 + t < w {
                img.put_pixel(x1 + t, y, color);
            }
            if x2 >= t {
                img.put_pixel(x2 - t, y, color);
            }
        }
    }
}

pub fn evaluate(test_ds: TimberDataset, device: &Device) {
    let mut model = LogDetector::new(device);
    let mut store = BurnpackStore::from_file("best_model.bpk");
    model
        .load_from(&mut store)
        .expect("Failed to load best_model.bpk");

    fs::create_dir_all("eval_out").ok();
    let batcher = TimberBatcher {
        img_size: 384,
        grid_size: 24,
        is_train: false,
    };

    let mut all_preds = Vec::new();
    let mut all_gts = Vec::new();
    let mut total_ms = 0.0;

    const SIZE: usize = 384;
    for i in 0..test_ds.len() {
        let item = test_ds.get(i).unwrap();
        let batch = burn::data::dataloader::batcher::Batcher::batch(&batcher, vec![item], device);

        let t0 = Instant::now();
        let preds = model.forward(batch.images.clone());
        total_ms += t0.elapsed().as_secs_f64() * 1000.0;

        let pred_boxes_all = decode_and_nms(preds, 0.05, 0.45);
        let gt_boxes = decode_targets(batch.targets);

        if i < 10 {
            let img_data = batch.images.into_data().try_to_vec::<f32>().unwrap();
            let mut canvas = RgbImage::new(SIZE as u32, SIZE as u32);
            for y in 0..SIZE {
                for x in 0..SIZE {
                    let idx = y * SIZE + x;
                    let r = (img_data[idx].clamp(0.0, 1.0) * 255.0) as u8;
                    let g = (img_data[SIZE * SIZE + idx].clamp(0.0, 1.0) * 255.0) as u8;
                    let b = (img_data[2 * SIZE * SIZE + idx].clamp(0.0, 1.0) * 255.0) as u8;
                    canvas.put_pixel(x as u32, y as u32, Rgb([r, g, b]));
                }
            }
            for gt in &gt_boxes {
                draw_rect(&mut canvas, gt, Rgb([0, 255, 0]));
            }
            for p in pred_boxes_all.iter().filter(|p| p.score >= 0.50) {
                draw_rect(&mut canvas, p, Rgb([255, 40, 40]));
            }
            canvas
                .save(Path::new(&format!("eval_out/test_{i:02}.png")))
                .ok();
        }
        all_preds.push(pred_boxes_all);
        all_gts.push(gt_boxes);
    }

    let ap50 = compute_ap(&all_preds, &all_gts, 0.50);
    let ap75 = compute_ap(&all_preds, &all_gts, 0.75);
    let mut ap_coco = 0.0;
    for t in 0..10 {
        let thresh = 0.50 + 0.05 * t as f32;
        ap_coco += compute_ap(&all_preds, &all_gts, thresh) / 10.0;
    }

    let mut tp = 0;
    let mut fp = 0;
    let total_gt: usize = all_gts.iter().map(|g| g.len()).sum();
    for (preds, gts) in all_preds.iter().zip(all_gts.iter()) {
        let mut matched = vec![false; gts.len()];
        for p in preds.iter().filter(|p| p.score >= 0.50) {
            let best = gts
                .iter()
                .enumerate()
                .map(|(idx, g)| (idx, p.iou(g)))
                .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
            if let Some((idx, iou)) = best {
                if iou >= 0.50 && !matched[idx] {
                    matched[idx] = true;
                    tp += 1;
                    continue;
                }
            }
            fp += 1;
        }
    }
    let precision = tp as f32 / (tp + fp).max(1) as f32;
    let recall = tp as f32 / total_gt.max(1) as f32;
    let f1 = 2.0 * precision * recall / (precision + recall + 1e-6);
    let avg_ms = total_ms / test_ds.len().max(1) as f64;

    println!("\n=== TEST SET EVALUATION ({} images) ===", test_ds.len());
    println!("AP@0.50:      {:.4}", ap50);
    println!("AP@0.75:      {:.4}", ap75);
    println!("AP@0.50:0.95: {:.4}", ap_coco);
    println!("Precision:    {:.4} (conf >= 0.50, IoU >= 0.50)", precision);
    println!("Recall:       {:.4} (conf >= 0.50, IoU >= 0.50)", recall);
    println!("F1 Score:     {:.4}", f1);
    println!(
        "Inference:    {:.2} ms/img ({:.1} FPS)",
        avg_ms,
        1000.0 / avg_ms
    );
    println!("Saved qualitative overlays to eval_out/test_00.png .. test_09.png");
}
