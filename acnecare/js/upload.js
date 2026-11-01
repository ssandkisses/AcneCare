/* ==========================================================================
   AI AcneCare — upload.js
   Drag & drop image upload + simulated CNN analysis pipeline.
   ========================================================================== */
(function () {
  'use strict';

  const dropzone = document.getElementById('dropzone');
  const fileInput = document.getElementById('fileInput');
  const previewWrap = document.getElementById('previewWrap');
  const previewImg = document.getElementById('previewImg');
  const analyzeBtn = document.getElementById('analyzeBtn');
  const removeBtn = document.getElementById('removeImage');
  if (!dropzone || !fileInput) return;

  function handleFiles(files) {
    const file = files[0];
    if (!file) return;
    const validTypes = ['image/png', 'image/jpeg', 'image/jpg'];
    if (!validTypes.includes(file.type)) {
      window.showToast && window.showToast('Format tidak didukung. Gunakan PNG / JPG / JPEG.', 'danger');
      return;
    }
    const reader = new FileReader();
    reader.onload = (e) => {
      previewImg.src = e.target.result;
      dropzone.classList.add('d-none');
      previewWrap.classList.remove('d-none');
      analyzeBtn.disabled = false;
    };
    reader.readAsDataURL(file);
  }

  // Click to browse
  dropzone.addEventListener('click', () => fileInput.click());
  fileInput.addEventListener('change', (e) => handleFiles(e.target.files));

  // Drag events
  ['dragenter', 'dragover'].forEach((evt) =>
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add('dragover');
    })
  );
  ['dragleave', 'drop'].forEach((evt) =>
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove('dragover');
    })
  );
  dropzone.addEventListener('drop', (e) => handleFiles(e.dataTransfer.files));

  // Remove image
  removeBtn &&
    removeBtn.addEventListener('click', () => {
      previewWrap.classList.add('d-none');
      dropzone.classList.remove('d-none');
      fileInput.value = '';
      analyzeBtn.disabled = true;
    });

  // ---- Simulated analysis pipeline ----
  const modal = document.getElementById('analyzingModal');
  const progressBar = document.getElementById('analysisProgress');
  const steps = document.querySelectorAll('.step-status');
  const stepLabels = [
    'Mendeteksi wajah',
    'Mengekstraksi fitur',
    'Menjalankan model CNN',
    'Memprediksi hasil',
    'Menyusun rekomendasi',
  ];

  analyzeBtn &&
    analyzeBtn.addEventListener('click', () => {
      if (!window.bootstrap || !modal) {
        window.location.href = 'result.html';
        return;
      }
      const bsModal = new bootstrap.Modal(modal, { backdrop: 'static', keyboard: false });
      bsModal.show();
      let progress = 0;
      let stepIndex = 0;
      steps.forEach((s) => s.classList.remove('active', 'done'));
      steps[0] && steps[0].classList.add('active');

      const interval = setInterval(() => {
        progress += Math.random() * 8 + 4;
        if (progress > 100) progress = 100;
        progressBar.style.width = progress + '%';
        progressBar.setAttribute('aria-valuenow', progress);

        const newStepIndex = Math.min(Math.floor((progress / 100) * steps.length), steps.length - 1);
        if (newStepIndex !== stepIndex) {
          steps[stepIndex].classList.remove('active');
          steps[stepIndex].classList.add('done');
          stepIndex = newStepIndex;
          steps[stepIndex].classList.add('active');
        }

        if (progress >= 100) {
          clearInterval(interval);
          steps[stepIndex].classList.remove('active');
          steps[stepIndex].classList.add('done');
          setTimeout(() => {
            window.location.href = 'result.html';
          }, 500);
        }
      }, 260);
    });
})();
