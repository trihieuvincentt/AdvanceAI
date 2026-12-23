(() => {
  "use strict";

  const MAX_FILE_SIZE = 10 * 1024 * 1024;
  const imageInput = document.querySelector("#image-input");
  const dropzone = document.querySelector("#dropzone");
  const selectedFile = document.querySelector("#selected-file");
  const preview = document.querySelector("#image-preview");
  const analyzeButton = document.querySelector("#analyze-button");
  const serviceStatus = document.querySelector("#service-status");
  const errorMessage = document.querySelector("#error-message");
  let currentFile = null;
  let previewUrl = null;

  function showError(message) {
    errorMessage.textContent = message;
    errorMessage.hidden = false;
  }

  function clearError() {
    errorMessage.textContent = "";
    errorMessage.hidden = true;
  }

  function formatFileSize(size) {
    if (size < 1024) return `${size} B`;
    return size < 1024 * 1024
      ? `${(size / 1024).toFixed(1)} KB`
      : `${(size / (1024 * 1024)).toFixed(1)} MB`;
  }

  function clearResults() {
    document.querySelector("#empty-result").hidden = false;
    document.querySelector("#analysis-result").hidden = true;
    document.querySelector("#result-badge").textContent = "ĐANG CHỜ";
    document.querySelector("#result-badge").className = "result-badge";
    document.querySelector("#reconstruction-block").hidden = true;
  }

  function resetImage() {
    currentFile = null;
    imageInput.value = "";
    selectedFile.hidden = true;
    dropzone.hidden = false;
    analyzeButton.disabled = true;
    serviceStatus.textContent = "Đang chờ ảnh";
    serviceStatus.parentElement.dataset.state = "";
    preview.removeAttribute("src");
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      previewUrl = null;
    }
    clearError();
    clearResults();
  }

  function setImage(file) {
    clearError();
    if (!file) return;
    if (!["image/png", "image/jpeg"].includes(file.type)) {
      showError("Định dạng chưa được hỗ trợ. Hãy chọn ảnh PNG hoặc JPG.");
      return;
    }
    if (file.size > MAX_FILE_SIZE) {
      showError("Ảnh vượt quá giới hạn 10 MB. Hãy chọn tệp nhỏ hơn.");
      return;
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    currentFile = file;
    previewUrl = URL.createObjectURL(file);
    preview.src = previewUrl;
    document.querySelector("#file-name").textContent = file.name;
    document.querySelector("#file-size").textContent = formatFileSize(file.size);
    selectedFile.hidden = false;
    dropzone.hidden = true;
    analyzeButton.disabled = false;
    serviceStatus.textContent = "Ảnh đã sẵn sàng";
    serviceStatus.parentElement.dataset.state = "ready";
    clearResults();
  }

  async function readResponse(response) {
    let data;
    try {
      data = await response.json();
    } catch (error) {
      throw new Error("Dịch vụ phân tích trả về dữ liệu không đọc được.");
    }
    if (!response.ok) {
      const detail = typeof data.detail === "string" ? data.detail : `Mã lỗi ${response.status}.`;
      throw new Error(detail);
    }
    return data;
  }

  function displayResult(data) {
    const isAnomaly = data.prediction === "anomaly";
    if (!isAnomaly && data.prediction !== "normal") {
      throw new Error("Kết quả không có nhãn prediction hợp lệ (normal hoặc anomaly).");
    }
    if (!Number.isFinite(data.reconstruction_error) || !Number.isFinite(data.threshold)) {
      throw new Error("Kết quả thiếu reconstruction_error hoặc threshold hợp lệ.");
    }

    document.querySelector("#empty-result").hidden = true;
    document.querySelector("#analysis-result").hidden = false;
    const badge = document.querySelector("#result-badge");
    badge.textContent = isAnomaly ? "BẤT THƯỜNG" : "BÌNH THƯỜNG";
    badge.className = `result-badge ${isAnomaly ? "is-anomaly" : "is-normal"}`;
    document.querySelector("#verdict-card").className = `verdict-card ${isAnomaly ? "is-anomaly" : "is-normal"}`;
    document.querySelector("#verdict-icon").textContent = isAnomaly ? "!" : "✓";
    document.querySelector("#verdict-text").textContent = isAnomaly
      ? "Phát hiện dấu hiệu bất thường"
      : "Ảnh nằm trong ngưỡng bình thường";
    document.querySelector("#error-value").textContent = data.reconstruction_error.toFixed(6);
    document.querySelector("#threshold-value").textContent = data.threshold.toFixed(6);

    if (typeof data.reconstructed_image === "string" && data.reconstructed_image) {
      document.querySelector("#result-original").src = previewUrl;
      document.querySelector("#result-reconstruction").src = data.reconstructed_image.startsWith("data:")
        ? data.reconstructed_image
        : `data:image/png;base64,${data.reconstructed_image}`;
      document.querySelector("#reconstruction-block").hidden = false;
    }
  }

  async function analyzeImage() {
    if (!currentFile) return;
    clearError();
    clearResults();
    analyzeButton.disabled = true;
    analyzeButton.classList.add("is-loading");
    document.querySelector("#analyze-label").textContent = "Đang phân tích…";
    serviceStatus.textContent = "Đang phân tích ảnh";
    serviceStatus.parentElement.dataset.state = "loading";

    try {
      const formData = new FormData();
      formData.append("image", currentFile);
      formData.append("model", document.querySelector("#model-select").value);
      formData.append("threshold", "P95");
      const response = await fetch("/api/analyze", { method: "POST", body: formData });
      const data = await readResponse(response);
      displayResult(data);
      serviceStatus.textContent = "Phân tích hoàn tất";
      serviceStatus.parentElement.dataset.state = "ready";
    } catch (error) {
      showError(
        `Không thể hoàn tất phân tích: ${error.message} ` +
        "Hãy kiểm tra dịch vụ API tại /api/analyze đã được khởi chạy chưa.",
      );
      serviceStatus.textContent = "Không kết nối được API";
      serviceStatus.parentElement.dataset.state = "error";
    } finally {
      analyzeButton.disabled = !currentFile;
      analyzeButton.classList.remove("is-loading");
      document.querySelector("#analyze-label").textContent = "Phân tích ảnh";
    }
  }

  imageInput.addEventListener("change", () => setImage(imageInput.files[0]));
  document.querySelector("#remove-file").addEventListener("click", resetImage);
  analyzeButton.addEventListener("click", analyzeImage);

  dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      imageInput.click();
    }
  });
  for (const eventName of ["dragenter", "dragover"]) {
    dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropzone.classList.add("is-dragging");
    });
  }
  for (const eventName of ["dragleave", "drop"]) {
    dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropzone.classList.remove("is-dragging");
    });
  }
  dropzone.addEventListener("drop", (event) => setImage(event.dataTransfer.files[0]));

  window.addEventListener("beforeunload", () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
  });
})();
