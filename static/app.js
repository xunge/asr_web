// ASR Frontend Application
class ASRApp {
    constructor() {
        // 使用API代理路径，前后端分离架构
        this.apiBase = window.location.origin;
        this.selectedModel = 'whisper-large-v3-turbo';
        this.audioFile = null;

        this.initializeElements();
        this.initializeEventListeners();
        this.loadAvailableModels();
        this.checkServerStatus();

        // 每30秒检查一次服务器状态
        setInterval(() => this.checkServerStatus(), 30000);
    }

    initializeElements() {
        // Model selection
        this.modelCards = document.getElementById('modelCards');

        // File upload
        this.uploadArea = document.getElementById('uploadArea');
        this.fileInput = document.getElementById('fileInput');
        this.fileInfo = document.getElementById('fileInfo');
        this.fileDetails = document.getElementById('fileDetails');

        // Audio player
        this.audioPlayerSection = document.getElementById('audioPlayerSection');
        this.audioPlayer = document.getElementById('audioPlayer');
        this.playbackSpeed = document.getElementById('playbackSpeed');
        this.speedValue = document.getElementById('speedValue');
        this.volumeControl = document.getElementById('volumeControl');
        this.volumeValue = document.getElementById('volumeValue');
        this.currentTime = document.getElementById('currentTime');
        this.duration = document.getElementById('duration');

        // Settings
        this.languageSelect = document.getElementById('languageSelect');
        this.taskSelect = document.getElementById('taskSelect');
        this.temperatureSlider = document.getElementById('temperatureSlider');
        this.temperatureValue = document.getElementById('temperatureValue');
        this.enableTimestamps = document.getElementById('enableTimestamps');

        // Controls
        this.startTranscription = document.getElementById('startTranscription');

        // Loading and results
        this.loadingSpinner = document.getElementById('loadingSpinner');
        this.resultSection = document.getElementById('resultSection');
        this.transcriptionText = document.getElementById('transcriptionText');
        this.resultModel = document.getElementById('resultModel');
        this.processingTime = document.getElementById('processingTime');
        this.detectedLanguage = document.getElementById('detectedLanguage');
        this.timelineSegments = document.getElementById('timelineSegments');

        // Server status
        this.serverStatus = document.getElementById('serverStatus');
        this.serverStatusText = document.getElementById('serverStatusText');

        // Text parts container (for long audio segmentation)
        this.textPartsContainer = document.getElementById('textPartsContainer');
    }

    initializeEventListeners() {
        // Model selection
        document.addEventListener('click', (e) => {
            if (e.target.closest('.model-card')) {
                this.selectModel(e.target.closest('.model-card'));
            }
        });

        // File upload
        this.fileInput.addEventListener('change', (e) => this.handleFileSelect(e));

        // Drag and drop
        this.uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            this.uploadArea.classList.add('dragover');
        });

        this.uploadArea.addEventListener('dragleave', () => {
            this.uploadArea.classList.remove('dragover');
        });

        this.uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            this.uploadArea.classList.remove('dragover');
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                this.handleFile(files[0]);
            }
        });

        
        // Settings
        this.temperatureSlider.addEventListener('input', (e) => {
            this.temperatureValue.textContent = e.target.value;
        });

        // Transcription
        this.startTranscription.addEventListener('click', () => this.startTranscriptionProcess());

        // Audio player controls
        this.playbackSpeed.addEventListener('input', (e) => this.updatePlaybackSpeed(e.target.value));
        this.volumeControl.addEventListener('input', (e) => this.updateVolume(e.target.value));

        // Audio player events
        this.audioPlayer.addEventListener('loadedmetadata', () => this.updateDuration());
        this.audioPlayer.addEventListener('timeupdate', () => this.updateCurrentTime());
        this.audioPlayer.addEventListener('ended', () => this.onAudioEnded());
    }

    async loadAvailableModels() {
        try {
            const response = await fetch(`${this.apiBase}/api/v1/models`);
            const data = await response.json();

            if (data.available_models) {
                this.renderModelCards(data.available_models, data.current_model);

                // 如果有当前加载的模型，更新选择状态
                if (data.current_model && data.loaded_models.includes(data.current_model)) {
                    this.selectedModel = data.current_model;
                    this.highlightSelectedModel(data.current_model);
                }
            }
        } catch (error) {
            console.error('Failed to load models:', error);
            this.showToast('无法加载可用模型', 'error');
        }
    }

    highlightSelectedModel(modelId) {
        // 移除所有选中状态
        document.querySelectorAll('.model-card').forEach(card => {
            card.classList.remove('selected');
            const icon = card.querySelector('.bi-cpu');
            if (icon) {
                icon.classList.remove('text-primary');
                icon.classList.add('text-muted');
            }
        });

        // 添加选中状态
        const selectedCard = document.querySelector(`[data-model="${modelId}"]`);
        if (selectedCard) {
            selectedCard.classList.add('selected');
            const icon = selectedCard.querySelector('.bi-cpu');
            if (icon) {
                icon.classList.remove('text-muted');
                icon.classList.add('text-primary');
            }
        }
    }

    renderModelCards(models, currentModel) {
        this.modelCards.innerHTML = '';

        Object.entries(models).forEach(([modelId, modelConfig]) => {
            const col = document.createElement('div');
            col.className = 'col-md-6 mb-3';

            const isSelected = modelId === currentModel || (currentModel === null && modelId === 'sensevoice-small');

            col.innerHTML = `
                <div class="model-card ${isSelected ? 'selected' : ''}" data-model="${modelId}">
                    <div class="d-flex align-items-center">
                        <div class="me-3">
                            <i class="bi bi-cpu fs-4 ${isSelected ? 'text-primary' : 'text-muted'}"></i>
                        </div>
                        <div>
                            <h6 class="mb-1">${modelConfig.display_name}</h6>
                            <small class="text-muted">${modelConfig.description}</small>
                        </div>
                    </div>
                    <div class="mt-2">
                        ${modelConfig.vllm_compatible ?
                            '<span class="badge bg-success">VLLM 加速</span>' :
                            '<span class="badge bg-secondary">标准加载</span>'}
                        <span class="badge bg-info ms-1">多语言</span>
                    </div>
                </div>
            `;

            this.modelCards.appendChild(col);

            if (isSelected) {
                this.selectedModel = modelId;
            }
        });
    }

    async selectModel(card) {
        const modelName = card.dataset.model;

        // 如果选择的是当前已加载的模型，只需要更新UI
        if (modelName === this.selectedModel) {
            this.showToast(`已经在使用模型: ${card.querySelector('h6').textContent}`, 'info');
            return;
        }

        // 显示加载状态
        const cardContent = card.querySelector('.d-flex');
        const originalContent = cardContent.innerHTML;
        cardContent.innerHTML = `
            <div class="me-3">
                <div class="spinner-border spinner-border-sm text-primary" role="status">
                    <span class="visually-hidden">Loading...</span>
                </div>
            </div>
            <div>
                <h6 class="mb-1">切换中...</h6>
                <small class="text-muted">正在加载${card.querySelector('h6').textContent}</small>
                <div class="progress mt-2" style="height: 4px;">
                    <div class="progress-bar progress-bar-striped progress-bar-animated" role="progressbar" style="width: 100%;"></div>
                </div>
            </div>
        `;
        card.style.pointerEvents = 'auto';

        // 禁用转录按钮
        this.startTranscription.disabled = true;
        this.startTranscription.innerHTML = '<i class="bi bi-hourglass-split"></i> 模型切换中（可能需要30-60秒）...';

        try {
            // 调用模型切换API
            const controller = new AbortController();
            const timeoutId = setTimeout(() => controller.abort(), 60000); // 60秒超时

            const response = await fetch(`${this.apiBase}/api/v1/models/switch`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    model_name: modelName
                }),
                signal: controller.signal
            });

            clearTimeout(timeoutId);

            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            const result = await response.json();

            if (result.status === 'success') {
                // Remove previous selection
                document.querySelectorAll('.model-card').forEach(c => {
                    c.classList.remove('selected');
                    const icon = c.querySelector('.bi-cpu');
                    if (icon) {
                        icon.classList.remove('text-primary');
                        icon.classList.add('text-muted');
                    }
                    c.style.pointerEvents = 'auto';
                });

                // Add selection to clicked card
                card.classList.add('selected');
                const icon = card.querySelector('.bi-cpu');
                if (icon) {
                    icon.classList.remove('text-muted');
                    icon.classList.add('text-primary');
                }

                // Update selected model
                this.selectedModel = modelName;

                // 恢复卡片内容
                cardContent.innerHTML = originalContent;

                // 恢复转录按钮
                this.startTranscription.innerHTML = '<i class="bi bi-play-fill"></i> 开始识别';
                if (this.audioFile) {
                    this.enableTranscriptionButton();
                }

                this.showToast(`已切换到模型: ${card.querySelector('h6').textContent}`, 'success');

                // 重新检查服务器状态
                setTimeout(() => this.checkServerStatus(), 1000);
            } else {
                throw new Error(result.error || '模型切换失败');
            }

        } catch (error) {
            console.error('Model switching error:', error);

            // 恢复卡片内容
            cardContent.innerHTML = originalContent;
            card.style.pointerEvents = 'auto';

            // 恢复转录按钮
            this.startTranscription.innerHTML = '<i class="bi bi-play-fill"></i> 开始识别';
            if (this.audioFile) {
                this.enableTranscriptionButton();
            }

            // 区分不同类型的错误
            let errorMessage = '模型切换失败';
            if (error.name === 'AbortError') {
                errorMessage = '模型切换超时，请稍后重试';
                this.showToast(errorMessage, 'warning');
            } else {
                errorMessage = `模型切换失败: ${error.message}`;
                this.showToast(errorMessage, 'error');
            }
        }
    }

    handleFileSelect(event) {
        const file = event.target.files[0];
        if (file) {
            this.handleFile(file);
        }
    }

    handleFile(file) {
        // Validate file type
        const validTypes = ['audio/wav', 'audio/mp3', 'audio/mpeg', 'audio/m4a', 'audio/flac', 'audio/ogg'];
        if (!validTypes.includes(file.type) && !file.name.match(/\.(wav|mp3|m4a|flac|ogg)$/i)) {
            this.showToast('请选择有效的音频文件', 'error');
            return;
        }

        // Validate file size (10GB)
        if (file.size > 10000 * 1024 * 1024) {
            this.showToast('文件大小超过10GB限制', 'error');
            return;
        }

        this.audioFile = file;
        this.displayFileInfo(file);
        this.enableTranscriptionButton();
        this.showToast('音频文件已加载', 'success');
    }

    displayFileInfo(file) {
        const fileSize = (file.size / 1024 / 1024).toFixed(2);
        const fileName = file.name;

        this.fileDetails.innerHTML = `
            <div><strong>文件名:</strong> ${fileName}</div>
            <div><strong>文件大小:</strong> ${fileSize} MB</div>
            <div><strong>文件类型:</strong> ${file.type || '未知'}</div>
        `;

        this.fileInfo.style.display = 'block';

        // Initialize audio player
        this.initializeAudioPlayer(file);
    }

    
    enableTranscriptionButton() {
        this.startTranscription.disabled = false;
    }

    async startTranscriptionProcess() {
        if (!this.audioFile) {
            this.showToast('请先上传音频文件', 'error');
            return;
        }

        // Show loading
        this.showLoading(true);
        this.hideResults();

        try {
            const formData = new FormData();

            // Add audio file
            formData.append('file', this.audioFile);

            // Add configuration
            const config = {
                language: this.languageSelect.value,
                task: this.taskSelect.value,
                temperature: parseFloat(this.temperatureSlider.value),
                return_timestamps: this.enableTimestamps.checked
            };

            formData.append('config', JSON.stringify(config));

            // Add model configuration
            const modelConfig = {
                model_name: this.selectedModel,
                use_vllm: this.selectedModel.includes('whisper')
            };

            formData.append('model_settings', JSON.stringify(modelConfig));

            // Send request
            const response = await fetch(`${this.apiBase}/api/v1/transcribe`, {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            const result = await response.json();

            if (result.status === 'success') {
                this.displayResults(result.result);
                this.showToast('语音识别完成！', 'success');
            } else {
                throw new Error(result.error || '识别失败');
            }

        } catch (error) {
            console.error('Transcription error:', error);
            this.showToast(`识别失败: ${error.message}`, 'error');
            this.displayResults({ error: error.message });
        } finally {
            this.showLoading(false);
        }
    }

    displayResults(result) {
        if (result.error) {
            this.transcriptionText.textContent = `错误: ${result.error}`;
            this.transcriptionText.style.borderLeftColor = '#f5222d';
            this.timelineSegments.innerHTML = '';
        } else {
            // Display main text with enhanced formatting for long text
            const text = result.text || '无识别结果';

            // 对于长文本，优化显示
            if (text.length > 500) {
                this.transcriptionText.style.whiteSpace = 'pre-wrap';
                this.transcriptionText.style.wordBreak = 'break-word';
                this.transcriptionText.style.lineHeight = '1.6';
                this.transcriptionText.style.fontSize = '1.0rem';
            }

            this.transcriptionText.textContent = text;
            this.transcriptionText.style.borderLeftColor = '#52c41a';

            // Display metadata
            this.resultModel.textContent = result.model || '未知';
            this.processingTime.textContent = `${(result.processing_time || 0).toFixed(2)}秒`;
            this.detectedLanguage.textContent = this.getLanguageName(result.language || 'zh');

            // 显示额外信息（如果有）
            let extraInfo = '';
            if (result.total_segments) {
                extraInfo += `<small class="text-muted">(${result.total_segments} 个音频分段)</small>`;
            }
            if (result.audio_duration) {
                extraInfo += `<small class="text-muted">音频时长: ${Math.floor(result.audio_duration / 60)}:${Math.floor(result.audio_duration % 60).toString().padStart(2, '0')}</small>`;
            }

            if (extraInfo) {
                this.resultModel.innerHTML = `${result.model || '未知'} ${extraInfo}`;
            }

            // Display segments if available
            if (result.segments && result.segments.length > 0) {
                this.displayTimelineSegments(result.segments);

                // 也显示文本分段
                if (result.text_parts && result.text_parts.length > 0) {
                    this.displayTextParts(result.text_parts);
                }
            } else {
                this.timelineSegments.innerHTML = '';
                this.textPartsContainer.innerHTML = '';
            }
        }

        this.resultSection.style.display = 'block';
    }

    displayTimelineSegments(segments) {
        this.timelineSegments.innerHTML = '<h6><i class="bi bi-clock-history"></i> 时间轴</h6>';

        segments.forEach((segment, index) => {
            const segmentDiv = document.createElement('div');
            segmentDiv.className = 'segment-item';

            const startTime = this.formatTime(segment.start || 0);
            const endTime = this.formatTime(segment.end || 0);

            segmentDiv.innerHTML = `
                <div class="segment-time">
                    <i class="bi bi-play-circle"></i> ${startTime} - ${endTime}
                </div>
                <div class="mt-1">${segment.text || ''}</div>
            `;

            this.timelineSegments.appendChild(segmentDiv);
        });
    }

    displayTextParts(textParts) {
        if (!this.textPartsContainer) return;

        this.textPartsContainer.innerHTML = '<h6><i class="bi bi-file-text"></i> 文本分段</h6>';

        const partsList = document.createElement('div');
        partsList.className = 'text-parts-list';

        textParts.forEach((part, index) => {
            const partDiv = document.createElement('div');
            partDiv.className = 'text-part-item';
            partDiv.innerHTML = `
                <div class="d-flex justify-content-between align-items-center mb-1">
                    <span class="badge bg-secondary">段落 ${index + 1}</span>
                    <span class="text-muted">${part.length} 字符</span>
                </div>
                <div class="text-content">${part}</div>
            `;
            partsList.appendChild(partDiv);
        });

        this.textPartsContainer.appendChild(partsList);
    }

    formatTime(seconds) {
        const minutes = Math.floor(seconds / 60);
        const remainingSeconds = Math.floor(seconds % 60);
        return `${minutes.toString().padStart(2, '0')}:${remainingSeconds.toString().padStart(2, '0')}`;
    }

    getLanguageName(code) {
        const languages = {
            'zh': '中文',
            'en': 'English',
            'ja': '日本語',
            'ko': '한국어',
            'auto': '自动检测'
        };
        return languages[code] || code;
    }

    showLoading(show) {
        this.loadingSpinner.style.display = show ? 'block' : 'none';
        this.startTranscription.disabled = show;
    }

    hideResults() {
        this.resultSection.style.display = 'none';
    }

    copyToClipboard() {
        const text = this.transcriptionText.textContent;
        navigator.clipboard.writeText(text).then(() => {
            this.showToast('文本已复制到剪贴板', 'success');
        }).catch(() => {
            this.showToast('复制失败', 'error');
        });
    }

    downloadResult() {
        const text = this.transcriptionText.textContent;
        const blob = new Blob([text], { type: 'text/plain;charset=utf-8' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `transcription_${new Date().toISOString().slice(0, 10)}.txt`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
        this.showToast('结果已下载', 'success');
    }

    resetAll() {
        this.audioFile = null;
        this.fileInfo.style.display = 'none';
        this.fileInput.value = '';
        this.hideAudioPlayer();
        this.hideResults();
        this.startTranscription.disabled = true;
        this.showToast('已重置，请重新上传音频文件', 'info');
    }

    async checkServerStatus() {
        try {
            const response = await fetch(`${this.apiBase}/health`);
            const data = await response.json();

            if (data.status === 'healthy') {
                this.serverStatus.className = 'status-indicator online';

                // 构建状态文本
                let statusText = '服务器在线';
                if (data.model_loaded) {
                    if (data.current_model) {
                        // 显示具体的模型名称
                        const modelName = this.getDisplayName(data.current_model);
                        statusText += ` - 当前模型: ${modelName}`;
                    } else {
                        statusText += ' - 模型已加载';
                    }
                } else {
                    statusText += ' - 模型未加载';
                }

                // 显示设备信息，处理undefined情况
                const device = data.device || 'unknown';
                if (data.gpu_available && device !== 'unknown') {
                    statusText += ` (${device})`;
                }

                this.serverStatusText.textContent = statusText;
            } else {
                throw new Error('Server unhealthy');
            }
        } catch (error) {
            this.serverStatus.className = 'status-indicator offline';
            this.serverStatusText.textContent = '服务器离线或不可用';
        }
    }

    getDisplayName(modelName) {
        // 将内部模型名转换为显示名称
        const nameMap = {
            'whisper-large-v3-turbo': 'Whisper Large V3 Turbo',
            'sensevoice-small': 'SenseVoice Small',
            'unknown': '未知模型',
            'loaded': '已加载'
        };

        // 处理 undefined, null 或空字符串的情况
        if (!modelName || modelName === undefined || modelName === null) {
            return '未知模型';
        }

        return nameMap[modelName] || modelName;
    }

    // =================== Audio Player Methods ===================

    initializeAudioPlayer(file) {
        try {
            // Create object URL for the audio file
            const audioUrl = URL.createObjectURL(file);

            // Set audio source
            this.audioPlayer.src = audioUrl;

            // Reset controls
            this.playbackSpeed.value = 1;
            this.speedValue.textContent = '1.0x';
            this.volumeControl.value = 1;
            this.volumeValue.textContent = '100%';

            // Show audio player
            this.audioPlayerSection.style.display = 'block';

            // Store the URL for cleanup
            this.audioUrl = audioUrl;

            this.showToast('音频播放器已就绪', 'success');
        } catch (error) {
            console.error('Error initializing audio player:', error);
            this.showToast('音频播放器初始化失败', 'error');
        }
    }

    updatePlaybackSpeed(speed) {
        this.audioPlayer.playbackRate = parseFloat(speed);
        this.speedValue.textContent = `${speed}x`;
    }

    updateVolume(volume) {
        this.audioPlayer.volume = parseFloat(volume);
        this.volumeValue.textContent = `${Math.round(volume * 100)}%`;
    }

    updateDuration() {
        if (this.audioPlayer.duration && !isNaN(this.audioPlayer.duration)) {
            this.duration.textContent = this.formatTime(this.audioPlayer.duration);
        }
    }

    updateCurrentTime() {
        if (this.audioPlayer.currentTime && !isNaN(this.audioPlayer.currentTime)) {
            this.currentTime.textContent = this.formatTime(this.audioPlayer.currentTime);
        }
    }

    onAudioEnded() {
        // Audio playback ended
        this.currentTime.textContent = this.duration.textContent;
        this.showToast('音频播放完成', 'info');
    }

    formatTime(seconds) {
        if (isNaN(seconds)) return '0:00';

        const minutes = Math.floor(seconds / 60);
        const remainingSeconds = Math.floor(seconds % 60);
        return `${minutes}:${remainingSeconds.toString().padStart(2, '0')}`;
    }

    hideAudioPlayer() {
        if (this.audioUrl) {
            // Cleanup object URL
            URL.revokeObjectURL(this.audioUrl);
            this.audioUrl = null;
        }

        this.audioPlayer.src = '';
        this.audioPlayerSection.style.display = 'none';
    }

    showToast(message, type = 'info') {
        const toast = document.getElementById('liveToast');
        const toastMessage = document.getElementById('toastMessage');
        const toastHeader = toast.querySelector('.toast-header i');

        // Update message
        toastMessage.textContent = message;

        // Update icon and color based on type
        toastHeader.className = 'bi me-2';
        switch (type) {
            case 'success':
                toastHeader.classList.add('bi-check-circle-fill', 'text-success');
                break;
            case 'error':
                toastHeader.classList.add('bi-exclamation-triangle-fill', 'text-danger');
                break;
            case 'warning':
                toastHeader.classList.add('bi-exclamation-triangle-fill', 'text-warning');
                break;
            default:
                toastHeader.classList.add('bi-info-circle-fill', 'text-primary');
        }

        // Show toast
        const bsToast = new bootstrap.Toast(toast);
        bsToast.show();
    }
}

// Initialize app when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    window.asrApp = new ASRApp();
});

// Check server status periodically
setInterval(() => {
    if (window.asrApp) {
        window.asrApp.checkServerStatus();
    }
}, 30000); // Check every 30 seconds