# Checklist phần việc của Nguyễn Hoàng Anh

Nguyễn Hoàng Anh phụ trách bộ dữ liệu Human Activity Recognition, thí nghiệm K-means trên không gian đặc trưng gốc, PCA, trực quan hóa và K-means trên không gian PCA. Checklist này phải được thực hiện theo `SHARED_CLUSTERING_PROTOCOL.md` để kết quả có thể ghép trực tiếp với phần Seeds và random feature subspace của Nguyễn Hoàng Minh.

## 1. Chuẩn bị môi trường và đọc quy ước chung

- [ ] Pull branch mới nhất và kiểm tra cấu trúc repository.
- [ ] Đọc `docs/LABWORK_REQUIREMENTS.md`.
- [ ] Đọc `docs/TASK_ASSIGNMENT.md`.
- [ ] Đọc kỹ `docs/SHARED_CLUSTERING_PROTOCOL.md`.
- [ ] Kiểm tra có thể import các hàm trong `src/clustering_utils.py`.
- [ ] Không tự định nghĩa lại metric nếu hàm dùng chung đã hỗ trợ.

**Hoàn thành khi** môi trường chạy được và đã hiểu rõ các thiết lập chung gồm `k` từ 2 đến 10, `k-means++`, `n_init=20`, `max_iter=300`, `tol=1e-4` và `random_state=42`.

## 2. Tải và tổ chức dữ liệu Human Activity Recognition

- [ ] Tải bộ **Human Activity Recognition Using Smartphones** từ UCI Machine Learning Repository.
- [ ] Ghi lại đường dẫn nguồn, tên bộ dữ liệu và thông tin trích dẫn.
- [ ] Giữ nguyên bản dữ liệu tải về trong `data/raw/` nếu kích thước phù hợp với quy định repository.
- [ ] Đọc đúng các tệp train, test, feature names, activity labels và subject identifiers.
- [ ] Ghép train và test theo đúng thứ tự cột.
- [ ] Đặt tên cột dựa trên feature names của UCI và kiểm tra tên trùng nếu có.

**Hoàn thành khi** có một bảng dữ liệu thống nhất gồm 10,299 quan sát, 561 đặc trưng, activity label và subject identifier được đọc đúng.

## 3. Kiểm tra chất lượng và tách dữ liệu

- [ ] Kiểm tra shape của từng tệp trước và sau khi ghép.
- [ ] Kiểm tra missing values, giá trị vô hạn và kiểu dữ liệu.
- [ ] Kiểm tra các hàng trùng lặp và ghi lại cách xử lý hoặc lý do giữ lại.
- [ ] Kiểm tra phân bố sáu activity labels.
- [ ] Kiểm tra số subject và phạm vi subject identifiers.
- [ ] Tách ma trận đặc trưng `X` khỏi activity label `y` và subject identifier.
- [ ] Xác nhận `X` chỉ có 561 đặc trưng đo từ cảm biến.
- [ ] Chuẩn hóa `X` bằng `StandardScaler` theo protocol chung.
- [ ] Lưu dữ liệu đã xử lý hoặc tạo lại được bằng notebook.

**Hoàn thành khi** activity label và subject identifier không xuất hiện trong ma trận dùng để fit K-means hoặc PCA. Nhãn chỉ được dùng sau khi fit để tính ARI và NMI.

## 4. Chạy K-means trên không gian đặc trưng gốc

- [ ] Dùng `evaluate_kmeans_grid` từ `src/clustering_utils.py`.
- [ ] Chạy lần lượt `k` từ 2 đến 10 trên dữ liệu đã chuẩn hóa.
- [ ] Thu thập inertia, Silhouette Score, Davies-Bouldin Index và Calinski-Harabasz Score.
- [ ] Thu thập ARI và NMI bằng activity labels được giữ ngoài quá trình fit.
- [ ] Ghi lại số vòng lặp và kích thước cluster nhỏ nhất, lớn nhất.
- [ ] Xuất bảng kết quả ra CSV trong `outputs/tables/`.
- [ ] Vẽ biểu đồ internal metrics theo `k`.
- [ ] Vẽ biểu đồ external metrics theo `k`.
- [ ] Nhận xét trường hợp các metric không đồng thuận.
- [ ] Chọn một giá trị `k` và bảo vệ lựa chọn bằng nhiều metric, không dựa riêng vào nhãn thật.

**Hoàn thành khi** có bảng kết quả đầy đủ cho `k=2..10`, hình minh họa và một đoạn giải thích rõ vì sao chọn `k` cuối cùng.

## 5. So sánh cách khởi tạo centroid

- [ ] Dùng `evaluate_initialization_stability` từ `src/clustering_utils.py`.
- [ ] Giữ `k` bằng giá trị đã chọn ở bước 4.
- [ ] So sánh `random` và `k-means++` qua 20 random seeds.
- [ ] Đặt `n_init=1` trong thí nghiệm này để thấy ảnh hưởng thực của điểm khởi tạo.
- [ ] So sánh inertia, silhouette, ARI, NMI, số vòng lặp và partition stability.
- [ ] Xuất toàn bộ kết quả từng lần chạy và bảng tổng hợp ra CSV.
- [ ] Vẽ ít nhất một hình thể hiện độ ổn định hoặc phân bố metric.
- [ ] Giải thích lựa chọn initialization dùng cho các thí nghiệm chính.

**Hoàn thành khi** có bằng chứng thực nghiệm về độ ổn định và hiệu quả của hai cách khởi tạo, không chỉ có kết quả từ một seed.

## 6. Fit PCA và chọn số thành phần

- [ ] Fit PCA trên toàn bộ ma trận HAR đã chuẩn hóa và không chứa nhãn.
- [ ] Lưu explained variance ratio của từng principal component.
- [ ] Tính cumulative explained variance.
- [ ] Xác định số components cần cho các ngưỡng 80%, 90% và 95% phương sai.
- [ ] Chọn một ngưỡng chính để so sánh clustering, ưu tiên 90% nếu không có lý do thực nghiệm để chọn ngưỡng khác.
- [ ] Ghi rõ số components và tỷ lệ giảm số chiều.
- [ ] Xuất bảng explained variance ra CSV.
- [ ] Tạo scree plot.
- [ ] Tạo cumulative explained-variance plot và đánh dấu các ngưỡng đã khảo sát.

**Hoàn thành khi** số components được lựa chọn có lý do rõ ràng và có thể tái tạo từ notebook.

## 7. Trực quan hóa dữ liệu trong không gian PCA

- [ ] Tạo biểu đồ PC1-PC2, tô màu theo activity label để diễn giải sau khi PCA đã fit.
- [ ] Tạo biểu đồ PC1-PC2, tô màu theo cluster của K-means nếu hình giúp giải thích kết quả.
- [ ] Tạo hình PC1-PC2-PC3 khi hình 3D bổ sung thông tin hữu ích.
- [ ] Ghi explained variance trên nhãn trục.
- [ ] Dùng tên activity dễ đọc thay cho mã số nếu có thể.
- [ ] Kiểm tra legend, cỡ chữ, độ phân giải và hiện tượng che khuất điểm.
- [ ] Lưu hình chất lượng cao trong `outputs/figures/`.

**Hoàn thành khi** mỗi hình đều có tiêu đề, nhãn trục, legend rõ ràng và có một nhận xét cụ thể để dùng trong báo cáo.

## 8. Chạy K-means trên không gian PCA

- [ ] Biến đổi HAR sang số components đã chọn ở bước 6.
- [ ] Chạy K-means với cùng `k`, initialization, `n_init`, `max_iter`, `tol` và random state như thí nghiệm trên không gian gốc.
- [ ] Tính cùng bộ internal và external metrics.
- [ ] Ghi thời gian chạy nếu nhóm quyết định dùng thời gian như tiêu chí phụ.
- [ ] Xuất bảng kết quả ra CSV.
- [ ] So sánh original space và PCA space.
- [ ] Không kết luận PCA tốt hơn chỉ dựa trên tốc độ hoặc một metric duy nhất.

**Hoàn thành khi** kết quả original và PCA có thể đặt cạnh nhau trong cùng một bảng mà không khác protocol clustering.

## 9. Bàn giao cho Nguyễn Hoàng Minh

- [ ] Bàn giao ma trận HAR đã chuẩn hóa hoặc code tạo lại ma trận đó.
- [ ] Bàn giao activity labels theo đúng thứ tự hàng.
- [ ] Bàn giao giá trị `k` cuối cùng và lý do lựa chọn.
- [ ] Bàn giao đầy đủ thiết lập K-means đã dùng.
- [ ] Bàn giao kết quả original space và PCA space theo cùng tên cột.
- [ ] Bàn giao số feature hoặc component của từng representation.
- [ ] Gửi danh sách chính xác các CSV và hình có thể dùng trong báo cáo.
- [ ] Chạy lại notebook từ đầu trước khi thông báo hoàn thành.

**Hoàn thành khi** Nguyễn Hoàng Minh có thể chạy random subspace và tạo bảng so sánh original, PCA và random subspace mà không cần đoán lại bất kỳ thiết lập nào.

## 10. Viết phần báo cáo được giao

- [ ] Viết mô tả ngắn về nguồn và ý nghĩa của bộ HAR.
- [ ] Mô tả cách ghép train và test, cách loại label và subject identifier khỏi đầu vào.
- [ ] Trình bày protocol K-means và cách chọn `k`.
- [ ] Trình bày thí nghiệm initialization.
- [ ] Trình bày cách chọn số principal components.
- [ ] Phân tích hình PCA 2D hoặc 3D.
- [ ] So sánh kết quả clustering giữa original space và PCA space.
- [ ] Dẫn chiếu trực tiếp mọi bảng và hình trong nội dung.
- [ ] Gắn trích dẫn UCI và tài liệu PCA tại đúng câu liên quan.
- [ ] Nêu hạn chế một cách cụ thể nhưng vẫn bảo vệ lựa chọn phương pháp của nhóm.

**Hoàn thành khi** phần viết có thể ghép vào báo cáo chung, số liệu khớp hoàn toàn với CSV và hình do notebook sinh ra.

## Kiểm tra cuối trước khi giao

- [ ] Notebook chạy từ đầu đến cuối mà không cần sửa thủ công giữa chừng.
- [ ] Không dùng activity label hoặc subject identifier làm feature.
- [ ] Không thay đổi protocol chung mà chưa ghi rõ lý do.
- [ ] Không chọn `k` chỉ vì HAR có sáu activity labels.
- [ ] Tất cả random seeds được ghi lại.
- [ ] Tất cả bảng và hình có tên tệp dễ hiểu.
- [ ] Số liệu trong nhận xét khớp với output đã lưu.
- [ ] Không commit file tạm, cache, dữ liệu thừa hoặc notebook chứa lỗi.
- [ ] Không ghi thông tin co-author không thuộc hai thành viên của nhóm trong commit.

## Các tệp dự kiến bàn giao

- `notebooks/02_har_kmeans.ipynb`
- `notebooks/03_har_pca.ipynb`
- Các bảng HAR trong `outputs/tables/`
- Các hình HAR và PCA trong `outputs/figures/`
- Dữ liệu xử lý cần thiết trong `data/processed/` hoặc code tạo lại dữ liệu
- Bản nháp nội dung báo cáo về HAR và PCA
