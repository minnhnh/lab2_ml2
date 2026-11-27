# Phân công công việc và kế hoạch 7 ngày

## Nguyên tắc chung

- Hai thành viên dùng chung định nghĩa tiền xử lý và metric.
- Nhãn thật không được đưa vào đầu vào của K-means.
- Mọi thí nghiệm có yếu tố ngẫu nhiên phải ghi lại seed.
- Kết quả dùng trong báo cáo phải được sinh từ notebook có thể chạy lại.
- Không thêm thuật toán mới sau khi đã đóng băng thí nghiệm nếu không phát hiện lỗi thực sự.
- Mỗi người phải kiểm tra chéo notebook và nội dung báo cáo của người còn lại.

## Nguyễn Hoàng Minh

Nguyễn Hoàng Minh phụ trách thiết kế chung, Seeds, random subspace và tích hợp kết quả.

### Công việc chính

1. Tạo cấu trúc thư mục cho data, notebooks, outputs và report.
2. Xây dựng hàm dùng chung để chạy K-means qua nhiều giá trị `k`.
3. Xây dựng hàm tính inertia, Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Score, Adjusted Rand Index và Normalized Mutual Information.
4. Kiểm tra, tiền xử lý và mô tả Seeds.
5. Chạy K-means trên Seeds với nhiều giá trị `k`.
6. So sánh `random` initialization với `k-means++` trên Seeds qua nhiều seed.
7. Chọn và bảo vệ giá trị `k` cho Seeds.
8. Tạo random feature subspaces cho Human Activity Recognition bằng nhiều seed.
9. Chạy K-means trên các random subspaces bằng protocol đã thống nhất.
10. Tổng hợp bảng so sánh original, PCA và random subspace.
11. Kiểm tra sự nhất quán giữa notebook, CSV, hình, bảng và nội dung báo cáo.
12. Tích hợp phiên bản báo cáo cuối và kiểm tra PDF trước khi nộp.

### Đầu ra cần bàn giao

- Notebook phân tích Seeds đã chạy hết.
- Mã đánh giá dùng chung cho cả nhóm.
- Bảng kết quả theo `k` của Seeds.
- Bảng so sánh initialization của Seeds.
- Kết quả nhiều lần chạy random subspace trên Human Activity Recognition.
- Bảng tổng hợp ba không gian đặc trưng.

## Nguyễn Hoàng Anh

Nguyễn Hoàng Anh phụ trách Human Activity Recognition, PCA và trực quan hóa dữ liệu nhiều chiều.

### Công việc chính

1. Tải Human Activity Recognition từ nguồn UCI và lưu thông tin nguồn dữ liệu.
2. Đọc đúng feature names, activity labels và các phần train/test.
3. Kiểm tra missing values, duplicate, kiểu dữ liệu và phạm vi feature.
4. Tạo ma trận clustering không chứa activity label hoặc subject identifier.
5. Chạy K-means trên dữ liệu gốc với nhiều giá trị `k`.
6. So sánh `random` initialization với `k-means++` qua nhiều seed.
7. Chọn và bảo vệ giá trị `k` cho Human Activity Recognition.
8. Fit PCA bằng protocol tiền xử lý đã thống nhất.
9. Xác định số components theo ngưỡng phương sai được công bố rõ ràng.
10. Tạo scree plot, cumulative explained-variance plot và hình PC1-PC2.
11. Tạo hình PC1-PC2-PC3 nếu hình này bổ sung thông tin hữu ích.
12. Chạy K-means trên PCA representation bằng cùng thiết lập so sánh.
13. Viết bản nháp phần kết quả Human Activity Recognition và PCA.

### Đầu ra cần bàn giao

- Notebook Human Activity Recognition K-means đã chạy hết.
- Notebook PCA đã chạy hết.
- Bảng kết quả theo `k` của Human Activity Recognition.
- Bảng so sánh initialization của Human Activity Recognition.
- Các hình PCA ở định dạng chất lượng cao.
- Kết quả clustering trên original và PCA spaces.

## Công việc chung

- Cùng chốt khoảng giá trị `k` và metric sau khi đối chiếu lecture slides.
- Cùng đọc và kiểm tra các kết luận quan trọng.
- Cùng giải thích những trường hợp metric không đồng thuận.
- Cùng rà soát trích dẫn và nguồn dataset.
- Chỉ một thành viên nộp báo cáo PDF cuối cùng.

## Kế hoạch 7 ngày

| Ngày | Mục tiêu | Điều kiện hoàn thành |
|---|---|---|
| 1 | Chuẩn bị dữ liệu và protocol | Hai dataset đọc được, nguồn được ghi lại, metric và khoảng `k` được chốt |
| 2 | Tiền xử lý và kiểm tra dữ liệu | Có bảng chất lượng dữ liệu và ma trận đầu vào không chứa nhãn |
| 3 | Hoàn thành Part 1 | Có kết quả nhiều `k`, initialization và lựa chọn `k` cho cả hai dataset |
| 4 | PCA trên Human Activity Recognition | Có số components, explained variance và hình 2D hoặc 3D |
| 5 | So sánh ba không gian | Có kết quả original, PCA và nhiều random subspaces trong một bảng chung |
| 6 | Viết và ghép báo cáo | Mọi bảng và hình đã được dẫn chiếu và giải thích trong nội dung |
| 7 | Tái lập và kiểm tra cuối | Notebook chạy lại thành công, số liệu khớp, PDF được kiểm tra từng trang |

## Điểm đóng băng thí nghiệm

Cuối ngày 5, nhóm dừng bổ sung phương pháp mới. Ngày 6 và ngày 7 chỉ dành cho kiểm tra, sửa lỗi, giải thích kết quả và hoàn thiện báo cáo. Ngoại lệ duy nhất là khi phát hiện kết quả hiện tại được tạo từ code hoặc dữ liệu sai.

