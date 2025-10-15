// AI-NIDS Dashboard JavaScript

let flowChart, pieChart;
let isDetectionRunning = false;
let updateInterval;

// Initialize dashboard
document.addEventListener('DOMContentLoaded', function() {
    initializeCharts();
    setupEventListeners();
    checkModelStatus();
    
    // Start periodic updates
    updateInterval = setInterval(updateDashboard, 2000);
});

function initializeCharts() {
    // Flow Chart (Line Chart)
    const flowCtx = document.getElementById('flowChart').getContext('2d');
    flowChart = new Chart(flowCtx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: 'Normal Flows',
                data: [],
                borderColor: '#28a745',
                backgroundColor: 'rgba(40, 167, 69, 0.1)',
                tension: 0.4,
                fill: true
            }, {
                label: 'Attack Flows',
                data: [],
                borderColor: '#dc3545',
                backgroundColor: 'rgba(220, 53, 69, 0.1)',
                tension: 0.4,
                fill: true
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    display: true,
                    position: 'top'
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    ticks: {
                        stepSize: 1
                    }
                }
            },
            animation: {
                duration: 750
            }
        }
    });

    // Pie Chart
    const pieCtx = document.getElementById('pieChart').getContext('2d');
    pieChart = new Chart(pieCtx, {
        type: 'doughnut',
        data: {
            labels: ['Normal', 'Attack'],
            datasets: [{
                data: [0, 0],
                backgroundColor: ['#28a745', '#dc3545'],
                borderWidth: 2,
                borderColor: '#fff'
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'bottom'
                }
            },
            animation: {
                animateRotate: true,
                duration: 1000
            }
        }
    });
}

function setupEventListeners() {
    document.getElementById('startBtn').addEventListener('click', startDetection);
    document.getElementById('stopBtn').addEventListener('click', stopDetection);
}

async function startDetection() {
    try {
        const response = await fetch('/api/start_detection', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            }
        });
        
        const result = await response.json();
        
        if (result.status === 'success') {
            isDetectionRunning = true;
            updateButtonStates();
            showNotification('Detection started successfully!', 'success');
        } else {
            showNotification('Failed to start detection: ' + result.message, 'error');
        }
    } catch (error) {
        showNotification('Error starting detection: ' + error.message, 'error');
    }
}

async function stopDetection() {
    try {
        const response = await fetch('/api/stop_detection', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            }
        });
        
        const result = await response.json();
        
        if (result.status === 'success') {
            isDetectionRunning = false;
            updateButtonStates();
            showNotification('Detection stopped successfully!', 'info');
        } else {
            showNotification('Failed to stop detection: ' + result.message, 'error');
        }
    } catch (error) {
        showNotification('Error stopping detection: ' + error.message, 'error');
    }
}

function updateButtonStates() {
    const startBtn = document.getElementById('startBtn');
    const stopBtn = document.getElementById('stopBtn');
    
    if (isDetectionRunning) {
        startBtn.disabled = true;
        startBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Running';
        stopBtn.disabled = false;
    } else {
        startBtn.disabled = false;
        startBtn.innerHTML = '<i class="fas fa-play"></i> Start Detection';
        stopBtn.disabled = true;
    }
}

async function updateDashboard() {
    try {
        await Promise.all([
            updateStats(),
            updateCharts(),
            updateAlerts(),
            updateFlows()
        ]);
    } catch (error) {
        console.error('Error updating dashboard:', error);
    }
}

async function updateStats() {
    try {
        const response = await fetch('/api/stats');
        const stats = await response.json();
        
        // Update stat cards with animation
        updateStatCard('totalFlows', stats.total_flows);
        updateStatCard('normalFlows', stats.normal_flows);
        updateStatCard('attackFlows', stats.attack_flows);
        updateStatCard('totalAlerts', stats.total_alerts);
        
        // Update pie chart
        pieChart.data.datasets[0].data = [stats.normal_flows, stats.attack_flows];
        pieChart.update('none');
        
    } catch (error) {
        console.error('Error updating stats:', error);
    }
}

function updateStatCard(elementId, newValue) {
    const element = document.getElementById(elementId);
    const currentValue = parseInt(element.textContent) || 0;
    
    if (newValue !== currentValue) {
        element.textContent = newValue;
        element.classList.add('updated');
        setTimeout(() => element.classList.remove('updated'), 500);
    }
}

async function updateCharts() {
    try {
        const response = await fetch('/api/flow_chart_data');
        const data = await response.json();
        
        // Update flow chart
        flowChart.data.labels = data.timestamps;
        flowChart.data.datasets[0].data = data.normal_flows;
        flowChart.data.datasets[1].data = data.attack_flows;
        flowChart.update('none');
        
    } catch (error) {
        console.error('Error updating charts:', error);
    }
}

async function updateAlerts() {
    try {
        const response = await fetch('/api/alerts');
        const alerts = await response.json();
        
        const alertsTable = document.getElementById('alertsTable');
        
        if (alerts.length === 0) {
            alertsTable.innerHTML = '<tr><td colspan="4" class="text-center text-muted">No alerts yet</td></tr>';
            return;
        }
        
        const alertsHtml = alerts.map(alert => `
            <tr class="new-alert">
                <td>${alert.timestamp}</td>
                <td><code>${alert.alert_id}</code></td>
                <td><span class="alert-badge severity-${alert.severity.toLowerCase()}">${alert.severity}</span></td>
                <td>
                    <span class="status-dot ${alert.ensemble_prediction ? 'attack' : 'normal'}"></span>
                    IF: ${alert.if_prediction}, LSTM: ${alert.lstm_prediction}
                </td>
            </tr>
        `).join('');
        
        alertsTable.innerHTML = alertsHtml;
        
    } catch (error) {
        console.error('Error updating alerts:', error);
    }
}

async function updateFlows() {
    try {
        const response = await fetch('/api/flows');
        const flows = await response.json();
        
        const flowsTable = document.getElementById('flowsTable');
        
        if (flows.length === 0) {
            flowsTable.innerHTML = '<tr><td colspan="5" class="text-center text-muted">No flows yet</td></tr>';
            return;
        }
        
        const flowsHtml = flows.map(flow => `
            <tr>
                <td>${flow.timestamp}</td>
                <td>
                    <span class="status-dot ${flow.prediction ? 'attack' : 'normal'}"></span>
                    <span class="${flow.prediction ? 'status-attack' : 'status-normal'}">
                        ${flow.prediction ? 'ATTACK' : 'NORMAL'}
                    </span>
                </td>
                <td><span class="badge ${flow.if_prediction ? 'bg-danger' : 'bg-success'}">${flow.if_prediction}</span></td>
                <td><span class="badge ${flow.lstm_prediction ? 'bg-danger' : 'bg-success'}">${flow.lstm_prediction}</span></td>
                <td>${Math.round(flow.bytes_per_sec).toLocaleString()}</td>
            </tr>
        `).join('');
        
        flowsTable.innerHTML = flowsHtml;
        
    } catch (error) {
        console.error('Error updating flows:', error);
    }
}

async function checkModelStatus() {
    try {
        const response = await fetch('/api/model_info');
        const modelInfo = await response.json();
        
        let statusHtml = '<h6>Model Status:</h6><ul class="list-unstyled">';
        statusHtml += `<li><i class="fas fa-${modelInfo.isolation_forest_exists ? 'check text-success' : 'times text-danger'}"></i> Isolation Forest Model</li>`;
        statusHtml += `<li><i class="fas fa-${modelInfo.lstm_model_exists ? 'check text-success' : 'times text-danger'}"></i> LSTM Model</li>`;
        statusHtml += `<li><i class="fas fa-${modelInfo.scaler_exists ? 'check text-success' : 'times text-danger'}"></i> Feature Scaler</li>`;
        statusHtml += `<li><i class="fas fa-${modelInfo.processed_data_exists ? 'check text-success' : 'times text-danger'}"></i> Processed Data</li>`;
        statusHtml += '</ul>';
        
        if (!modelInfo.isolation_forest_exists || !modelInfo.lstm_model_exists) {
            statusHtml += '<div class="alert alert-warning mt-3">Some models are missing. Please train models first using: <code>python main.py --mode train</code></div>';
        }
        
        // You can show this in a modal or status area
        console.log('Model Status:', modelInfo);
        
    } catch (error) {
        console.error('Error checking model status:', error);
    }
}

function showNotification(message, type = 'info') {
    // Create notification element
    const notification = document.createElement('div');
    notification.className = `alert alert-${type === 'error' ? 'danger' : type} alert-dismissible fade show position-fixed`;
    notification.style.cssText = 'top: 20px; right: 20px; z-index: 9999; min-width: 300px;';
    
    notification.innerHTML = `
        ${message}
        <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
    `;
    
    document.body.appendChild(notification);
    
    // Auto remove after 5 seconds
    setTimeout(() => {
        if (notification.parentNode) {
            notification.parentNode.removeChild(notification);
        }
    }, 5000);
}

// Handle window visibility change to pause/resume updates
document.addEventListener('visibilitychange', function() {
    if (document.hidden) {
        clearInterval(updateInterval);
    } else {
        updateInterval = setInterval(updateDashboard, 2000);
        updateDashboard(); // Update immediately when page becomes visible
    }
});

// Handle page unload
window.addEventListener('beforeunload', function() {
    clearInterval(updateInterval);
});