document.addEventListener('DOMContentLoaded', () => {
  // --- UI Elements ---
  const btnMethodLine = document.getElementById('btn-method-line');
  const btnMethodCurve = document.getElementById('btn-method-curve');
  const inputCannyLow = document.getElementById('input-canny-low');
  const inputCannyHigh = document.getElementById('input-canny-high');
  const valCannyLow = document.getElementById('val-canny-low');
  const valCannyHigh = document.getElementById('val-canny-high');
  
  const dropZone = document.getElementById('drop-zone');
  const fileInput = document.getElementById('file-input');
  const btnSample = document.getElementById('btn-sample');
  const btnDownload = document.getElementById('btn-download');
  
  const stageEmpty = document.getElementById('stage-empty');
  const stageViewport = document.getElementById('stage-viewport');
  const imgOriginal = document.getElementById('img-original');
  const imgProcessed = document.getElementById('img-processed');
  const loader = document.getElementById('loader');
  
  const statLatency = document.getElementById('stat-latency');
  const statRoadType = document.getElementById('stat-road-type');
  const statCurvature = document.getElementById('stat-curvature');

  // --- App State ---
  let activeMethod = 'line';
  let selectedFile = null;
  let processedImageBase64 = null;

  // --- Toggle Method Selection ---
  const setMethod = (method) => {
    activeMethod = method;
    if (method === 'line') {
      btnMethodLine.classList.add('active');
      btnMethodCurve.classList.remove('active');
    } else {
      btnMethodCurve.classList.add('active');
      btnMethodLine.classList.remove('active');
    }
    
    // Auto re-process if we already have an active image
    if (selectedFile) {
      processImage();
    }
  };

  btnMethodLine.addEventListener('click', () => setMethod('line'));
  btnMethodCurve.addEventListener('click', () => setMethod('curve'));

  // --- Sliders Sync ---
  inputCannyLow.addEventListener('input', (e) => {
    valCannyLow.textContent = e.target.value;
  });
  inputCannyHigh.addEventListener('input', (e) => {
    valCannyHigh.textContent = e.target.value;
  });

  // Re-process on slider change release (change event rather than input to avoid firing 60 times a second)
  inputCannyLow.addEventListener('change', () => {
    if (selectedFile) processImage();
  });
  inputCannyHigh.addEventListener('change', () => {
    if (selectedFile) processImage();
  });

  // --- Drag and Drop File Handlers ---
  dropZone.addEventListener('click', () => fileInput.click());

  dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
  });

  dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('dragover');
  });

  dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    
    if (e.dataTransfer.files.length > 0) {
      handleFileSelect(e.dataTransfer.files[0]);
    }
  });

  fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
      handleFileSelect(e.target.files[0]);
    }
  });

  const handleFileSelect = (file) => {
    if (!file.type.match('image.*')) {
      alert('Please upload a valid image file (PNG, JPG, JPEG).');
      return;
    }
    selectedFile = file;
    
    // Show previews
    const reader = new FileReader();
    reader.onload = (e) => {
      imgOriginal.src = e.target.result;
      stageEmpty.style.display = 'none';
      stageViewport.style.display = 'grid';
      processImage();
    };
    reader.readAsDataURL(file);
  };

  // --- Call Lane Detection API ---
  const processImage = async () => {
    if (!selectedFile) return;

    // Show loading state
    loader.style.display = 'flex';
    btnDownload.disabled = true;
    
    const formData = new FormData();
    formData.append('file', selectedFile);
    formData.append('method', activeMethod);
    formData.append('canny_low', inputCannyLow.value);
    formData.append('canny_high', inputCannyHigh.value);

    try {
      const response = await fetch('/api/detect', {
        method: 'POST',
        body: formData
      });

      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.detail || 'Failed to analyze lanes');
      }

      const result = await response.json();
      
      if (result.success) {
        imgProcessed.src = result.image;
        processedImageBase64 = result.image;
        btnDownload.disabled = false;

        // Update stats
        statLatency.textContent = `${result.time_ms} ms`;
        statRoadType.textContent = result.road_type;
        
        if (result.curvature === 9999 || result.curvature === 0) {
          statCurvature.textContent = '∞ (Straight)';
        } else {
          statCurvature.textContent = `${result.curvature} px`;
        }
      }
    } catch (error) {
      console.error(error);
      alert(`Error processing image: ${error.message}`);
    } finally {
      loader.style.display = 'none';
    }
  };

  // --- Load Demo Image ---
  btnSample.addEventListener('click', async () => {
    try {
      const response = await fetch('/sample_road.png');
      if (!response.ok) throw new Error('Could not fetch sample road image.');
      const blob = await response.blob();
      const file = new File([blob], 'sample_road.png', { type: 'image/png' });
      handleFileSelect(file);
    } catch (err) {
      console.error(err);
      alert(`Could not load demo image: ${err.message}`);
    }
  });

  // --- Download Result Image ---
  btnDownload.addEventListener('click', () => {
    if (!processedImageBase64) return;
    
    const link = document.createElement('a');
    link.href = processedImageBase64;
    link.download = `lane_detected_${activeMethod}_${Date.now()}.jpg`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  });
});
