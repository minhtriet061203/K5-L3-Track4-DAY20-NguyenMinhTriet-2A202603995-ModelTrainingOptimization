# Nguyễn Minh Triết (2A202603995) · Lab N20

## 1. Bài toán và dữ liệu

- **Bài toán:** phát hiện đồ bảo hộ lao động (object detection) trên ảnh công trường. Có 12 lớp gồm người, `helmet` / `no_helmet`, `vest` / `no_vest`, `gloves` / `no_gloves`, `boots` / `no_boots`, `goggles`, `forklift`…
- **Dữ liệu:** `construction-ppe` của Ultralytics, license **CC BY 4.0**, tổng 1.000 ảnh. Bộ này được `tools/prepare_data.py --source construction-ppe` tải về rồi chia lại (seed 0) thành **600 train / 200 val / 200 test**. Script bảo đảm không ảnh nào nằm ở hai split cùng lúc. Tên ảnh không có thông tin video hay buổi chụp nên chia theo từng ảnh, không dùng `--group`. Hạn chế của cách chia này nằm ở mục 8.
- **Model:** `yolo26n.pt` (pretrained COCO), framework Ultralytics 8.4.226.
- **Metric:** chính là **mAP50-95** trên val, phụ là **recall** trên val.
- **Người dùng:** cán bộ an toàn công trường, dùng model để cảnh báo người không đội mũ, không mặc áo phản quang… **Bỏ sót** (người thiếu đồ bảo hộ mà không bị phát hiện) đắt hơn báo nhầm, vì báo nhầm chỉ tốn một lần kiểm tra lại. Vì vậy recall là metric phụ bắt buộc phải theo dõi.

## 2. Baseline

- Model `yolo26n.pt`, `epochs=30`, `imgsz=640`, `batch=16`, `seed=0` và `1`.
- **Optimizer AdamW, `lr0=0.002`, đặt tay** (không dùng `optimizer=auto`, vì chế độ đó bỏ qua `lr0`). Lịch LR linear, warmup 3 epoch.
  **LR thật sự** theo `results.csv` (cột `lr/pg0`): đỉnh **0.00185**, không phải 0.002, vì lịch linear đã bắt đầu giảm ngay trong lúc warmup. LR ở epoch cuối là 0.000086.
- Thiết bị: Kaggle **Tesla T4**, torch 2.11.0+cu130, Python 3.13. **~4.3 phút/run** (tính cả val).
- Kết quả trên val (200 ảnh):

| Run | mAP50-95 | mAP50 | Precision | Recall |
|---|---:|---:|---:|---:|
| base_s0 | 0.5175 | 0.7321 | 0.8516 | 0.6754 |
| base_s1 | 0.5146 | 0.7381 | 0.8614 | 0.6825 |

Lệnh:

```bash
python tools/prepare_data.py --source construction-ppe
python tools/train.py --name base_s0 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 seed=0 optimizer=AdamW lr0=0.002
python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml --preview
```

## 3. Chẩn đoán

![Đường cong train/val của base_s0](runs/base_s0/n20_curves.png)

- **Đường cong:** train box loss giảm đều từ 1.69 xuống 1.17. Val box loss cũng giảm, từ 1.80 xuống 1.12, và **không đi lên lại**, nên **không có dấu hiệu overfit**. Val mAP50-95 tăng nhanh trong 5 epoch đầu, sau đó tăng chậm nhưng không dừng: 0.503 ở epoch 20, 0.517 ở epoch 30. **Epoch tốt nhất là epoch cuối cùng.** `plots.py` cũng ghi *"best mAP in the last 2 epochs (+0.012 over the last 7): still climbing"*.
  → Model đang **chưa hội tụ / hơi underfit**: 30 epoch là chưa đủ.
- **LR:** không có dấu hiệu LR quá cao (loss không dao động mạnh, không có spike). Nửa sau lịch linear, LR đã giảm xuống rất thấp nên model học chậm.
- **Ảnh lỗi trên val** (`runs/_val/base_s0_val/val_batch*_pred.jpg`):

![Dự đoán của base_s0 trên val](figures/val_pred_base_s0.png)

  1. **Vật nhỏ, confidence thấp:** `goggles`, `gloves` thường chỉ đạt 0.3–0.6, trong khi `helmet` và `boots` thường ≥ 0.8. Kính và găng tay chỉ chiếm vài chục pixel trên ảnh 640.
  2. **Nhầm cặp lớp "có / không":** trên cùng một bàn tay hoặc cái đầu có lúc ra đồng thời `gloves` và `no_gloves`, hoặc `helmet` và `no_helmet` (ví dụ ô hàng 2 cột 4, hàng 4 cột 2). Model nhận ra vị trí nhưng chưa chắc trạng thái.
  3. **Vật bị che hoặc cắt ở mép ảnh:** người bị xe nâng che, hay tay ở mép khung hình, thì thường bị báo `no_gloves` / `no_boots` với confidence thấp. Đây có thể là báo nhầm.
- **Giả thuyết kiểm được:**
  - **H1 (lịch LR):** lịch linear giảm LR quá sớm khi model còn đang học. Giữ LR cao lâu hơn rồi mới giảm (WSD) có thể tăng mAP. → kỹ thuật `wsd`
  - **H2 (ánh sáng):** ảnh công trường có độ sáng rất khác nhau (trong nhà, ngoài trời, ngược sáng). Tăng augmentation độ sáng có thể giúp tổng quát tốt hơn. → kỹ thuật `hsv`
  - **H3 (fine-tune):** fine-tune toàn bộ trên 600 ảnh có thể làm hỏng đặc trưng pretrained. Đóng băng backbone trước rồi mới mở (LP-FT) có thể giữ đặc trưng tốt hơn. → kỹ thuật `lpft`

## 4. Thí nghiệm

Metric chính: **mAP50-95 (val)**. Metric phụ: **recall (val)**. Mọi run đều dùng chung `yolo26n`, 30 epoch, `imgsz=640`, `batch=16`, AdamW `lr0=0.002`, seed 0. Mỗi kỹ thuật đổi **một** yếu tố.

| Run | Thay đổi so với baseline | Giả thuyết kiểm | Metric chính trên val | Metric phụ trên val | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| base_s0 | — | — | 0.5175 | 0.6754 | 4.3 | mốc so sánh |
| wsd_s0 | lịch LR WSD (`--schedule wsd --decay 0.2`) | H1 | 0.5171 | 0.6719 | 4.3 | ngang baseline (−0.0004) |
| hsv_s0 | `hsv_v=0.6` (augmentation độ sáng) | H2 | 0.5157 | 0.6771 | 4.4 | ngang baseline (−0.0018), precision cao hơn (0.873 so với 0.852) |
| lpft_s0 | LP-FT: đóng băng 10 layer trong 10 epoch, rồi mở và fine-tune 20 epoch | H3 | 0.4914 | 0.6309 | 4.3 | **thất bại**: −0.026 mAP, −0.045 recall |
| base_s1 | như base_s0, seed 1 | — | 0.5146 | 0.6825 | 4.3 | seed thứ hai cho so sánh ghép cặp |
| wsd_s1 | như wsd_s0, seed 1 | H1 | 0.5185 | 0.6855 | 4.3 | seed thứ hai cho so sánh ghép cặp |

![val mAP50-95 các run seed 0](runs/val_bars.png)

**Giải thích:**
- **WSD (H1):** LR đỉnh thật sự là 0.002 (cao hơn mức 0.00185 của linear) và giữ nguyên đến 80% số epoch. Ở epoch 20, WSD **còn kém** baseline (0.486 so với 0.503 ở seed 0, 0.479 so với 0.502 ở seed 1). Sang pha decay (6 epoch cuối), WSD đuổi kịp và về ngang baseline. Như vậy đổi hình dạng lịch LR không giải quyết được vấn đề chính là **thiếu số epoch**: cả hai lịch đều dừng khi mAP vẫn đang tăng. H1 **không được xác nhận** ở 30 epoch.
- **HSV (H2):** mAP và recall gần như không đổi, precision tăng khoảng 0.02. Có thể val (cùng nguồn với train) không có nhiều ảnh với độ sáng khác biệt, nên augmentation không thể hiện được lợi ích. Augmentation mạnh hơn cũng làm train box loss cuối cao hơn một chút (1.177 so với 1.165), tức là bài học khó hơn trong cùng 30 epoch. H2 **chưa kiểm được** với val này. Cần một tập val có ánh sáng khác mới kết luận được.
- **LP-FT (H3):** đây là kỹ thuật tệ nhất. Sau 10 epoch đóng băng, mAP chỉ đạt 0.460. Pha fine-tune tiếp theo dùng LR thấp hơn 10 lần (`lr0=0.0002`, `ft_lr_mult=0.1`) và không có warmup, nên chỉ kéo lên được 0.491. Với 600 ảnh và 12 lớp **khác hẳn COCO** (no_helmet, no_gloves…), backbone cần thích nghi nhiều. Đóng băng nó và dùng LR nhỏ làm model **càng underfit hơn**, trong khi chẩn đoán cho thấy baseline vốn đã thiếu học. H3 **bị bác bỏ**: fine-tune toàn bộ không làm hỏng đặc trưng pretrained trong bài này.

Tổng thời gian GPU: 6 run × ~4.3 phút ≈ **26 phút T4**, chưa tính smoke test và các bước evaluate.

## 5. So sánh công bằng

Chọn `wsd` dựa trên **val seed 0**: trong 3 kỹ thuật, wsd có mAP cao nhất (0.5171, ngang baseline). `lpft` bị loại vì rõ ràng tệ hơn. Sau đó chạy seed 1 cho cả baseline và wsd rồi so sánh ghép cặp bằng `compare.py`:

```text
metric: map50_95 (val)   pairs: 2 seeds [0, 1]
  seed 0:  A 0.5175  B 0.5171  B-A -0.0004
  seed 1:  A 0.5146  B 0.5185  B-A +0.0038
mean B-A +0.0017   [min, max] of 2 paired differences [-0.0004, +0.0038]   sign-flip p = 1.000 (smallest possible with n=2: 0.500)
verdict: not enough evidence either way: the interval crosses 0 (this is NOT 'the same')

metric: recall (val)   pairs: 2 seeds [0, 1]
  seed 0:  A 0.6754  B 0.6719  B-A -0.0035
  seed 1:  A 0.6825  B 0.6855  B-A +0.0030
mean B-A -0.0003   [min, max] of 2 paired differences [-0.0035, +0.0030]   sign-flip p = 1.000
verdict: not enough evidence either way: the interval crosses 0 (this is NOT 'the same')
```

(Khối trên được viết lại theo định dạng output của `compare.py`, số làm tròn 4 chữ số từ `runs/compare_base_vs_wsd_val_map50_95.json` và `runs/compare_base_vs_wsd_val_recall.json`.)

- **mAP50-95:** hai seed cho hiệu **ngược dấu**, khoảng [−0.0004, +0.0038] **cắt 0**. Recall cũng vậy: [−0.0035, +0.0030].
- **Đọc đúng mức:** với 2 seed và 30 epoch, **chưa đủ bằng chứng** để nói WSD tốt hơn hay kém hơn baseline, theo cả mAP lẫn recall. Đây **không** có nghĩa là "hai cái bằng nhau": độ dao động giữa các seed của baseline (0.5175 so với 0.5146, chênh khoảng 0.003) lớn ngang với hiệu cần đo. Muốn kết luận cần ≥ 5 cặp seed để tính CI bootstrap.
- WSD cũng **không đổi recall lấy mAP**: recall trung bình gần như không đổi (−0.0003).
- Vẫn chốt `wsd` để làm test vì đây là kỹ thuật được chọn trên val từ trước. Về hiệu năng, có thể coi nó tương đương baseline.

Baseline: base
Cấu hình chốt: wsd

## 6. Ngưỡng

![Precision, recall, F1 theo ngưỡng trên val của wsd_s0](runs/wsd_s0/threshold.png)

- Quy tắc: **tối đa F1 trên val** (`python tools/calibrate.py runs/wsd_s0`), chọn **hoàn toàn trên val**.
- Ngưỡng chọn **0.41**: P **0.889**, R **0.650**.
- Mặc định 0.25 của thư viện: P 0.792, R 0.697.
- Ngưỡng 0.41 đổi khoảng 4.8 điểm recall lấy khoảng 9.7 điểm precision.
- **Khuyến nghị cho người dùng ở mục 1:** vì bỏ sót người thiếu đồ bảo hộ đắt hơn báo nhầm, thực tế nên dùng **ngưỡng thấp hơn**, chẳng hạn 0.25 hoặc chọn theo `--rule recall --target 0.7` trên val, để ưu tiên recall. Ngưỡng F1 0.41 là ngưỡng dùng để báo cáo test trong lab này. Ngưỡng theo recall nên chọn lại trên val trước khi triển khai, và test không được dùng để chọn.

## 7. Test (một lần)

- Model chốt: **`wsd_s0`**, ngưỡng **0.4104** (chọn trên val ở mục 6).
- Lệnh: `python tools/evaluate.py runs/wsd_s0 --data data/construction-ppe/data.yaml --split test --final --reuse`
- Số lượt đo test theo `runs/TEST_LOG.txt`: **1 lần** (`2026-12-04 13:38:25  wsd_s0  threshold=0.4104`).

| Split | mAP50-95 | mAP50 | Precision | Recall |
|---|---:|---:|---:|---:|
| val (wsd_s0) | 0.5171 | 0.7286 | 0.8480 | 0.6719 |
| **test (wsd_s0)** | **0.5240** | **0.7353** | **0.8712** | **0.6703** |

Precision/recall trên test được tính ở ngưỡng 0.41, còn mAP không phụ thuộc ngưỡng. Test **không khác val nhiều** (mAP +0.007, recall gần như bằng nhau). Điều này hợp lý vì val và test được chia ngẫu nhiên từ cùng một nguồn ảnh và có cùng kích thước (200 ảnh). Mức chênh +0.007 nằm trong dao động giữa các seed. Không nên hiểu là "model tốt hơn trên test", vì val đã bị dùng để chọn kỹ thuật và ngưỡng nên số val có thể hơi lạc quan.

## 8. Hạn chế và bước tiếp

- **Ít seed:** chỉ 2 cặp seed cho baseline và wsd, các kỹ thuật khác chỉ có 1 seed. Kết luận "hsv ngang baseline" hay "lpft kém hơn" dựa trên 1 run. Riêng lpft kém khoảng 0.026, lớn hơn nhiều so với dao động giữa seed (~0.003), nên kết luận đó khá chắc. Kết luận về hsv thì không.
- **Ít epoch:** mọi run đều dừng khi mAP vẫn đang tăng (epoch tốt nhất = epoch 30). Các kỹ thuật so sánh ở trạng thái chưa hội tụ.
- **Dữ liệu:** 600 ảnh train, một nguồn duy nhất. Split chia theo từng ảnh vì không có thông tin buổi chụp, nên nếu có ảnh gần trùng (cùng cảnh, khác góc) thì có thể bị rò rỉ giữa train và val/test. Val 200 ảnh đã được dùng để chọn kỹ thuật và ngưỡng.
- **Chưa có số đo theo từng lớp:** các lớp nhỏ như `goggles`, `gloves` có thể kém hơn nhiều so với con số trung bình.
- **Nếu có thêm 20 giờ GPU:**
  1. Chạy **60–100 epoch** cho baseline và wsd. Đây là điều đường cong gợi ý mạnh nhất, và WSD có thể chỉ thể hiện lợi thế khi train đủ dài.
  2. Chạy ≥ 5 seed cho cấu hình tốt nhất để có CI bootstrap.
  3. Thử `imgsz=800/960` cho vật nhỏ (goggles, gloves) và `model=yolo26s.pt` để kiểm tra giả thuyết underfit do model quá nhỏ.
- **Nếu có thêm 500 ảnh có nhãn:** ưu tiên ảnh có nhiều trường hợp `no_*`, vật bị che và ảnh thiếu sáng. Đồng thời tạo một val riêng từ công trường khác để kiểm tra thật sự khả năng tổng quát (và kiểm tra lại H2).

## 9. Cách chạy lại

Thiết bị: Kaggle, GPU Tesla T4, Python 3.13.16, torch 2.11.0+cu130, ultralytics 8.4.226. Notebook dùng để chạy: [`notebooks/n20_kaggle.ipynb`](notebooks/n20_kaggle.ipynb) (bản Kaggle của `n20_colab.ipynb`: bật GPU T4 + Internet, điền URL fork vào `REPO`, chạy lần lượt các ô). Các lệnh tương đương:

```bash
pip install -r requirements.txt

# dữ liệu (chia 600/200/200, seed 0)
python tools/prepare_data.py --source construction-ppe
D=data/construction-ppe/data.yaml
C="epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002"

# baseline + 3 kỹ thuật, seed 0
python tools/train.py --name base_s0 data=$D $C seed=0
python tools/evaluate.py runs/base_s0 --data $D --preview
python tools/plots.py runs/base_s0
python tools/train.py --name wsd_s0 --schedule wsd --decay 0.2 data=$D $C seed=0
python tools/evaluate.py runs/wsd_s0 --data $D
python tools/train.py --name hsv_s0 data=$D $C hsv_v=0.6 seed=0
python tools/evaluate.py runs/hsv_s0 --data $D
python tools/train.py --name lpft_s0 --lpft 10 --freeze-layers 10 data=$D $C seed=0
python tools/evaluate.py runs/lpft_s0 --data $D
python tools/plots.py runs/base_s0 runs/wsd_s0 runs/hsv_s0 runs/lpft_s0 --bars --out runs/val_bars.png

# seed 1 cho baseline và cấu hình chốt, so sánh ghép cặp
python tools/train.py --name base_s1 data=$D $C seed=1
python tools/evaluate.py runs/base_s1 --data $D
python tools/train.py --name wsd_s1 --schedule wsd --decay 0.2 data=$D $C seed=1
python tools/evaluate.py runs/wsd_s1 --data $D
python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric map50_95
python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric recall

# ngưỡng trên val, test một lần
python tools/calibrate.py runs/wsd_s0
python tools/evaluate.py runs/wsd_s0 --data $D --split test --final --reuse
python verify.py
```
