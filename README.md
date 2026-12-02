# YOLO Pre-Annotation Pipeline

## Taxonomy Mapping V1

Bước này định nghĩa 8 lớp Object Detection dùng chung giữa BDD100K và YOLO26 pretrained COCO. Bảng ánh xạ, các lớp ngoài phạm vi và chính sách giữ nhãn được cấu hình trong [configs/taxonomy.yaml](configs/taxonomy.yaml). COCO ID là chỉ số lớp trong `model.names` của [Ultralytics](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml).

### Chạy trên Windows PowerShell

Chạy từ thư mục gốc của dự án với Python 3.11 trở lên.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.taxonomy_report
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Script đọc `bdd100k_labels_images_train.json` và `bdd100k_labels_images_val.json` trong `data/raw/bdd100k/labels/` bằng streaming. Mỗi nhãn có khóa `box2d` được tính một lần. Số bản ghi khớp tên ảnh JPG trên đĩa được ghi riêng trong JSON để đối chiếu với EDA. Kết quả được ghi vào [mapping_report.json](reports/taxonomy/mapping_report.json) và [mapping_report.csv](reports/taxonomy/mapping_report.csv).

### Tra cứu

`TaxonomyMapper.map_bdd(name)` nhận tên lớp BDD100K. `map_coco(class_id_or_name)` nhận COCO ID kiểu số nguyên hoặc tên lớp chính xác. Hai hàm trả về trạng thái và `project_id` khi có ánh xạ. `project_to_sources(project_id)` tra ngược về tên BDD100K, tên COCO và COCO ID.

| Trạng thái | Ý nghĩa |
| --- | --- |
| `MAPPED` | Có Project ID theo bảng V1. |
| `OUT_OF_SCOPE` | Lớp đã biết nằm ngoài 8 lớp V1. |
| `UNKNOWN` | Tên hoặc ID đúng định dạng nhưng vắng trong taxonomy. |
| `INVALID` | Giá trị sai kiểu, thiếu hoặc có định dạng không hợp lệ. |

### Vùng ignore cho benchmark person

`rider` và `traffic sign` có trạng thái `OUT_OF_SCOPE`. Giữ nguyên nhãn gốc và tọa độ `box2d` của `rider` trong `data/raw/` để benchmark có thể dùng vùng này khi đánh giá `person`. Báo cáo đánh dấu các dòng `rider` bằng trường `person_evaluation_ignore`. Việc áp dụng vùng ignore thuộc bước triển khai benchmark sau này.

### Kiểm tra model.names

Script tìm các checkpoint Detection có tên chuẩn `yolo26n.pt`, `yolo26s.pt`, `yolo26m.pt`, `yolo26l.pt` hoặc `yolo26x.pt` ở thư mục gốc và bên trong `models/`. Với tên hoặc vị trí khác, truyền đường dẫn tới checkpoint `.pt` có sẵn. Môi trường chạy cần có `ultralytics` hỗ trợ YOLO26 để đọc checkpoint.

```powershell
.\.venv\Scripts\python.exe -m scripts.taxonomy_report --weights .\models\yolo26n.pt
```

Lệnh đọc metadata của checkpoint cục bộ. Khi thiếu checkpoint, báo cáo ghi `SKIPPED_NO_LOCAL_WEIGHTS`. Khi metadata sai hoặc checkpoint không đọc được, báo cáo ghi chênh lệch hoặc lý do và lệnh trả về mã lỗi.
