# PeopleCount · Mã nguồn khóa luận đề tài 39

Nguyễn Hồng Phúc và Phạm Hữu Phúc. PeopleCount phát hiện và theo dõi người trong video, rồi đếm lượt qua vạch theo hai chiều.

| Phần | Vị trí |
| --- | --- |
| Gradio, suy luận, WBF, tracking, bộ đếm và đánh giá | `SourceCode/04_MaNguon_Code/pipeline_2026-12-06_195923/` |
| Chuẩn bị dữ liệu, gợi ý nhãn và giao diện rà soát | `SourceCode/04_MaNguon_Code/preprocessing/` |
| Huấn luyện detector và tái kiểm tra forgetting | `SourceCode/04_MaNguon_Code/training/`, `SourceCode/04_MaNguon_Code/forgetting/` |
| Cấu hình RT, Acc và kết quả chọn tham số | `SourceCode/05_KetQuaThucNghiem/` |

Các tệp trọng số trong gói nộp cần được đặt tại đúng đường dẫn dưới `SourceCode` theo `TrongSo.json`. Xem `NguonDuLieuMau.txt` để lấy video mẫu công khai. Các bước huấn luyện với Camera 1 yêu cầu dữ liệu và manifest được cấp quyền.

## Chạy ứng dụng

Cài Python 3.14 và FFmpeg. Chạy các lệnh sau từ thư mục gốc của kho:

```sh
cd SourceCode
export PYTHONPATH=04_MaNguon_Code/pipeline_2026-12-06_195923
python -m pip install -r "$PYTHONPATH/requirements_pipeline.txt"
python -m peoplecount.demo_app --port 7860
```

Mở `http://127.0.0.1:7860`, tải video lên, chọn cấu hình, đặt hai đầu mút vạch và phía IN, rồi chọn **Preview line** và **Run**. Xem kết quả trong MP4 và bảng **Counts**.

- [Hướng dẫn sử dụng](HuongDanSuDung.pdf)
- [Các bước chạy train và forgetting](CachChayTrainVaForgetting.txt)
- [Nguồn dữ liệu mẫu](NguonDuLieuMau.txt)
- [Đường dẫn và mã băm trọng số](TrongSo.json)
