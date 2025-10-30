// TaniCare - Palm Tree Detection System JavaScript

document.addEventListener('DOMContentLoaded', function() {
    // Elements
    const uploadArea = document.getElementById('uploadArea');
    const fileInput = document.getElementById('fileInput');
    const previewArea = document.getElementById('previewArea');
    const previewImage = document.getElementById('previewImage');
    const btnRemove = document.getElementById('btnRemove');
    const uploadForm = document.getElementById('uploadForm');
    const btnDetect = document.getElementById('btnDetect');
    const loadingSection = document.getElementById('loadingSection');
    const resultsSection = document.getElementById('resultsSection');
    const btnNewDetection = document.getElementById('btnNewDetection');
    const btnDownload = document.getElementById('btnDownload');
    
    // Parameters
    const confidenceInput = document.getElementById('confidence');
    const iouInput = document.getElementById('iou');
    const confValue = document.getElementById('confValue');
    const iouValue = document.getElementById('iouValue');

    let currentResultImage = null;

    // Upload Area Click
    uploadArea.addEventListener('click', () => {
        fileInput.click();
    });

    // File Input Change
    fileInput.addEventListener('change', handleFileSelect);

    // Drag and Drop
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('dragover');
    });

    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('dragover');
    });

    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('dragover');
        
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            fileInput.files = files;
            handleFileSelect();
        }
    });

    // Remove Image
    btnRemove.addEventListener('click', () => {
        fileInput.value = '';
        previewArea.style.display = 'none';
        uploadArea.style.display = 'block';
        previewImage.src = '';
    });

    // Parameter Sliders
    confidenceInput.addEventListener('input', (e) => {
        confValue.textContent = parseFloat(e.target.value).toFixed(2);
    });

    iouInput.addEventListener('input', (e) => {
        iouValue.textContent = parseFloat(e.target.value).toFixed(2);
    });

    // Form Submit
    uploadForm.addEventListener('submit', handleFormSubmit);

    // New Detection Button
    btnNewDetection.addEventListener('click', () => {
        resultsSection.style.display = 'none';
        fileInput.value = '';
        previewArea.style.display = 'none';
        uploadArea.style.display = 'block';
        previewImage.src = '';
        window.scrollTo({ top: 0, behavior: 'smooth' });
    });

    // Download Button
    btnDownload.addEventListener('click', () => {
        if (currentResultImage) {
            const link = document.createElement('a');
            link.href = currentResultImage;
            link.download = `palm_detection_result_${Date.now()}.png`;
            link.click();
        }
    });

    // Functions
    function handleFileSelect() {
        const file = fileInput.files[0];
        if (!file) return;

        // Validate file type
        const validTypes = ['image/png', 'image/jpeg', 'image/jpg', 'image/bmp', 'image/tiff'];
        if (!validTypes.includes(file.type)) {
            alert('Format file tidak valid! Gunakan: PNG, JPG, JPEG, BMP, atau TIFF');
            return;
        }

        // Validate file size (16MB max)
        if (file.size > 16 * 1024 * 1024) {
            alert('Ukuran file terlalu besar! Maksimal 16MB');
            return;
        }

        // Show preview
        const reader = new FileReader();
        reader.onload = (e) => {
            previewImage.src = e.target.result;
            uploadArea.style.display = 'none';
            previewArea.style.display = 'block';
        };
        reader.readAsDataURL(file);
    }

    async function handleFormSubmit(e) {
        e.preventDefault();

        if (!fileInput.files[0]) {
            alert('Pilih gambar terlebih dahulu!');
            return;
        }

        // Hide results and show loading
        resultsSection.style.display = 'none';
        loadingSection.style.display = 'block';
        btnDetect.disabled = true;

        // Prepare form data
        const formData = new FormData();
        formData.append('file', fileInput.files[0]);
        formData.append('confidence', confidenceInput.value);
        formData.append('iou', iouInput.value);

        try {
            const response = await fetch('/upload', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (data.error) {
                throw new Error(data.error);
            }

            // Display results
            displayResults(data);

        } catch (error) {
            console.error('Error:', error);
            alert(`Terjadi kesalahan: ${error.message}`);
        } finally {
            loadingSection.style.display = 'none';
            btnDetect.disabled = false;
        }
    }

    function displayResults(data) {
        // Store result image
        currentResultImage = data.image;

        // Update stats
        document.getElementById('totalTrees').textContent = data.total_trees;
        
        const avgConf = data.detections.length > 0 
            ? data.detections.reduce((sum, d) => sum + d.score, 0) / data.detections.length 
            : 0;
        document.getElementById('avgConfidence').textContent = (avgConf * 100).toFixed(1) + '%';
        
        document.getElementById('usedConfidence').textContent = data.parameters.confidence.toFixed(2);

        // Display result image
        document.getElementById('resultImage').src = data.image;

        // Populate detections table
        const tbody = document.getElementById('detectionsTableBody');
        tbody.innerHTML = '';

        data.detections.forEach((det, index) => {
            const row = document.createElement('tr');
            row.innerHTML = `
                <td>#${index + 1}</td>
                <td>${det.class_name}</td>
                <td>${(det.score * 100).toFixed(1)}%</td>
                <td>(${Math.round(det.center_x)}, ${Math.round(det.center_y)})</td>
                <td>${Math.round(det.radius)}px</td>
            `;
            tbody.appendChild(row);
        });

        // Show results section
        resultsSection.style.display = 'block';
        
        // Scroll to results
        setTimeout(() => {
            resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }, 100);
    }
});
