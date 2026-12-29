# TF-C trên Sensor Logger 6 kênh

## Bản TF-C đang sử dụng

Mạng giữ nguyên hai nhánh thời gian và tần số. Quá trình tinh chỉnh bắt đầu từ `tfc_pretrained.pt` sau 40 epoch tiền huấn luyện. Cả hai nhánh, hai projector và đầu phân loại đều được cập nhật. Mô hình nhận sáu kênh cảm biến, không sử dụng tên tệp hoặc nhãn để dự đoán.

Dữ liệu tinh chỉnh lấy từ [Sensor Logger trên Kaggle](https://www.kaggle.com/datasets/vuvandat000099/sensor-logger-dataset). Tệp ZIP có mã SHA-256 khác bản gốc. Tất cả mã mẫu, nhóm tổ tiên và tập con khớp với `models/evaluation_split.csv`. Sau khi đảo phép chuẩn hóa có sẵn của kho dữ liệu, chương trình chỉ dùng 3.120 cửa sổ huấn luyện để tính độ lệch chuẩn từng kênh. Để loại bỏ sai lệch cố định của cảm biến, hệ thống trừ mức nền riêng của từng kênh trước khi chia cho độ lệch chuẩn này.

Mỗi cấu hình được tinh chỉnh 40 epoch bằng AdamW, tốc độ học giảm theo lịch cosine từ 0,0006 xuống 0,00003, batch 128, hệ số làm trơn nhãn 0,08. Cả hai dùng nhiễu nhẹ và dịch vòng theo thời gian. Cấu hình thứ nhất lấy mức nền bằng trung bình toàn cửa sổ. Cấu hình thứ hai lấy trung bình 12 điểm đầu và 12 điểm cuối. Cách chuẩn hóa chỉ dùng mức nền cố định của tập huấn luyện đã bị loại vì dự đoán thay đổi khi cộng độ lệch cảm biến trong ca D10. Trong từng lần chạy, chọn epoch theo accuracy trên validation, dùng macro-F1 khi bằng điểm. Sau đó so sánh 1, 5, 9 và 15 độ dịch trên cùng 1.040 mẫu validation. Chi tiết nằm trong [selection.json](../models/selection.json).

Cấu hình được chọn ở epoch 31 (mức nền `edges`) dùng trung bình trượt 9 điểm, rồi lấy trung bình đầu ra trước softmax của cùng một mạng tại 5 độ dịch từ −10 đến +10 bước, cách nhau 5 bước. Nhiệt độ 0,95 được chọn theo cross-entropy trên validation. Tham số này thay đổi xác suất hiển thị và giữ nguyên thứ tự các lớp.

| Phiên bản TF-C | Số mẫu đúng trên tập kiểm thử | Accuracy |
|---|---:|---:|
| Bản gốc | 412/1.040 | 39,62% |
| Lần tinh chỉnh cục bộ trước | 504/1.040 | 48,46% |
| Bản hiện tại | 544/1.040 | 52,31% |

Bản hiện tại đạt 54,13% accuracy trên validation và 52,94% macro-F1 trên test. Có 56/208 mẫu vuốt trái bị nhận nhầm thành vuốt xuống. Các lần thử dùng lại cùng tập kiểm thử để báo cáo kết quả. Cần thu thêm dữ liệu tách theo người và phiên ghi để đánh giá khả năng nhận diện cử chỉ của người mới.

Xem [lệnh tái lập](../README.md#training-and-evaluation). Lần tinh chỉnh này chạy với PyTorch 2.16.0+cpu. Cấu hình triển khai giữ nguyên phiên bản trong `requirements.txt`.

## Quy trình gốc trước khi tinh chỉnh

Các thông số dưới đây mô tả lần huấn luyện gốc, gồm cả bước tạo trọng số tiền huấn luyện được dùng lại.

## Dữ liệu và phép chia

- Bản gốc: `datasets/Sensor_logger.zip`, giữ nguyên byte. SHA-256: `451c770fedf11b305a8d03ab5cb79140671d23686bcce6242443f0540918e643`.
- 20.800 cửa sổ không nhãn để pre-training; 5.200 cửa sổ có nhãn, mỗi nhãn 1.040 mẫu.
- Fine-tuning: 3.120 train / 1.040 validation / 1.040 test. Tách theo tổ tiên augmentation có trong manifest, seed 42/43. Chọn checkpoint bằng macro-F1 validation; chỉ đánh giá test ở cuối.
- Mỗi mẫu: 178 bước × 6 kênh `acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z`. Không đổi nhãn nguồn; chỉ ánh xạ tên `rotate` thành khóa API `circle` để tương thích giao diện cũ.
- Kiểm tra 24 mẫu CSV so với NPY, tính hash ZIP, kiểm tra trùng mẫu chính xác và tổ tiên đã biết giữa pre-training và held-out.
- Dữ liệu có augmentation; thiếu ID bản ghi/session gốc. Không thể loại trừ quan hệ nguồn chưa được ghi trong manifest. Đây không phải đánh giá trên người dùng/session hoàn toàn độc lập.

## Mạng và huấn luyện

Hai Transformer encoder học biểu diễn thời gian và biên độ FFT, mỗi encoder có hai lớp; hai projector 128 chiều; ghép hai biểu diễn qua MLP phân loại 5 lớp. `batch_first=True` để các mẫu không tương tác với nhau qua trục batch.

Pre-training dùng NT-Xent thời gian, NT-Xent tần số và time-frequency consistency theo phương trình 1–4 của bài báo TF-C. Fine-tuning cập nhật cả hai encoder, projector và bộ phân loại bằng cross-entropy. Đây là bản điều chỉnh 6 kênh cho Sensor Logger, không phải bản tái lập điểm benchmark trong bài báo.

- 40 epoch pre-training + 40 epoch fine-tuning.
- Batch 128, Adam lr 0,0003, betas (0,9; 0,99), seed 42.
- Lambda 0,2; temperature 0,2; margin 1,0.
- Z-score từng cửa sổ, cùng một hàm `prepare_window` khi train và khi dự đoán.
- Augmentation thời gian: jitter, scale, circular shift, permutation 4 đoạn. Augmentation tần số: thêm hoặc bỏ 10% bin.

## Tệp kết quả

| Tệp | Vai trò |
|---|---|
| `tfc_pretrained.pt` | Trọng số encoder sau pre-training |
| `tfc_finetuned.pt` | Toàn mạng tại epoch được chọn trên validation |
| `gesture_real_v1.joblib` | Adapter TF-C dùng trực tiếp bởi web |
| `training_history.json` | Loss và chỉ số từng epoch |
| `training_report.json` | Cấu hình, kết quả, hash trọng số, bằng chứng trọng số đã cập nhật |
| `data_audit.json` | Kiểm tra dữ liệu đầu vào và giới hạn đánh giá |
| `classification_report.json` | Precision/recall/F1 từng lớp |
| `evaluation_split.csv` | Sample ID, augmentation ancestor và phép chia |
| `test_predictions.npz` | Xác suất và nhãn test để kiểm tra lại báo cáo |

Để chạy lại quy trình gốc trong bản sao riêng của dự án, dùng lệnh `python train_tfc.py --data datasets/Sensor_logger.zip --pre-epochs 40 --fine-epochs 40 --threads 4`.

Để xác minh bản đã huấn luyện, dùng lệnh `python scripts/verify_tfc_release.py`.

## Nguồn phương pháp

- Zhang et al., *Self-Supervised Contrastive Pre-Training for Time Series via Time-Frequency Consistency*, NeurIPS 2022: https://arxiv.org/abs/2206.08496
- Mã nguồn tham khảo: https://github.com/mims-harvard/TFC-pretraining ; giấy phép upstream lưu tại `third_party/TFC_LICENSE`.

Mã PCA và tài liệu cũ được giữ để tham khảo; bản baseline cũ nằm trong `models/baseline_pca`. API chỉ chấp nhận adapter TF-C, không tự chuyển về PCA.
